"""Captioning-specific dataset-size and bounded throughput planning analyses."""


def analyze_split_sizes() -> None:
    """Measure training-vocabulary coverage using train and fixed val captions only."""
    from collections import Counter
    import json
    from pathlib import Path
    from .io import iter_coco_json_records,save_json
    from .splits import ROOT,SETS,DEFAULT_SET,load_split_set,select_ids
    from .tokenizer import words
    p=ROOT/'datasets/coco_caption_karpathy/annotations';definition=load_split_set()
    parent=[r['id'] for r in iter_coco_json_records(p/'captions_train.json','images')]
    sizes=[2000,5000,10000,20000,len(parent)]
    selected={n:set(select_ids(parent,'train',n)) for n in sizes}
    counters={n:Counter() for n in sizes}; captions=Counter(); lengths=Counter(); truncated=Counter()
    for row in iter_coco_json_records(p/'captions_train.json','annotations'):
        tokens=words(row['caption'])
        for n in sizes:
            if row['image_id'] in selected[n]:
                counters[n].update(
                    tokens,
                );captions[n]+=1;lengths[n]+=len(
                    tokens,
                );truncated[n]+=len(
                    tokens,
                )>38
    val=Counter();val_ids=set(definition['image_ids']['val'])
    for row in iter_coco_json_records(p/'captions_val.json','annotations'):
        if row['image_id'] in val_ids:val.update(words(row['caption']))
    rows=[]
    for n in sizes:
        counter=counters[n];vocab=set(
            sorted(
                (w for w, c in counter.items() if c >= 5),
                key=lambda w: (-counter[w], w),
            )[:9996],
        )
        rows.append({'train_images':n,'caption_pairs':captions[n],'vocabulary_size_including_special':len(
            vocab,
        )+4,
                     'val_token_coverage':sum(
                         (c for w, c in val.items() if w in vocab),
                     )/sum(
                         val.values(),
                     ),
                     'val_type_coverage':len(vocab & val.keys())/len(val),
                     'mean_caption_length':lengths[n]/captions[n],
                     'caption_truncation_fraction_at_40_tokens':truncated[n]/captions[n]})
    report={'split_set':DEFAULT_SET,'validation_images':1000,'validation_image_ids_sha256':definition['splits']['val']['image_ids_sha256'],
            'tokenizer':'captioning.tokenizer.words, min_count=5, max_size=10000',
            'test_used_for_design':False,'candidates':rows}
    save_json(SETS/'selection_analysis.json',report);print(json.dumps(report,indent=2))


def benchmark_training() -> None:
    """Validate 384px frozen/unfrozen configurations and measure bounded throughput."""
    import gc
    import json
    import time
    import torch
    from ..models.transformer_captioner import DEFAULT_BACKBONE
    from .io import save_json
    from .dataset import CaptionDataset, load_coco_caption_split
    from ..models import build_model
    from .splits import ROOT, SETS, load_split_set
    from .tokenizer import Vocabulary
    from .dataset import collate_captions
    from torch.utils.data import DataLoader
    from ..losses import build_loss
    from vision_language.lib_common.runtime import precision_context
    from vision_language.lib_common.runtime import configure_device, verify_allocator

    definition = load_split_set()
    reference = ROOT / definition["splits"]["train"]["reference"]
    device, resources = configure_device("cuda:0", 15, 2, 2)
    verify_allocator(device, resources)
    vocabulary = Vocabulary.from_training_file(
        reference,
        image_ids=definition['image_ids']['train'],
    )
    ids = definition["image_ids"]["train"][:32]
    images, captions = load_coco_caption_split(reference, image_ids=ids)
    criterion, _ = build_loss()
    rows = []
    for train_backbone in (False, True):
        model = build_model("A", {"backbone_name": DEFAULT_BACKBONE, "image_size": 384,
                                  "train_backbone": train_backbone,
                                  "decoder": {
                                      'vocabulary_size': len(vocabulary.tokens),
                                  }}).to(device)
        source = model.backbone_source
        data = CaptionDataset(reference, images, captions, model.transform, vocabulary)
        optimizer = torch.optim.AdamW(model.optimizer_groups(3e-4, 1e-5))
        batch = next(iter(DataLoader(data, batch_size=32, collate_fn=collate_captions)))
        batch["images"] = batch["images"].to(device)
        batch["tokens"] = batch["tokens"].to(device)
        durations = []
        gradient = None
        torch.cuda.reset_peak_memory_stats()
        for step in range(8):
            torch.cuda.synchronize()
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            with precision_context(device):
                loss = criterion(model.forward_train(batch), batch)
            loss.backward()
            parameter = model.backbone.encoder.patch_embed.proj.weight
            if train_backbone:
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise AssertionError("Unfrozen backbone did not receive finite gradients")
                gradient = float(parameter.grad.norm())
            elif parameter.grad is not None:
                raise AssertionError("Frozen backbone unexpectedly received gradients")
            optimizer.step()
            torch.cuda.synchronize()
            if step >= 3:
                durations.append(time.monotonic() - started)
        rows.append({"image_size":384,"train_backbone":train_backbone,"batch_size":32,
                     "measured_steps":5,"seconds_per_update":sum(durations)/len(durations),
                     "caption_pairs_per_second":32/(sum(durations)/len(durations)),
                     "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                     "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                     "backbone_gradient_norm":gradient,"feature_cache":False})
        del loss, optimizer, model, parameter
        gc.collect()
        torch.cuda.empty_cache()
    report={"purpose":"implementation validation and throughput only, not accuracy results",
            "candidate":"A","input_size":384,"backbone":source,
            "vocabulary_size":len(vocabulary.tokens),"includes_image_decode_and_transform":True,
            "resources":resources,"measurements":rows,
            "excludes":"epoch validation, final test evaluation and checkpoint IO"}
    save_json(SETS / "throughput_analysis.json",report)
    print(json.dumps(report,indent=2))
