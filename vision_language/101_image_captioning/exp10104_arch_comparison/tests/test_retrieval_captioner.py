"""CPU-only D0 tests using tiny random CLIP/GPT-2 and synthetic train captions."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.retrieval import CaptionIndex
from captioning.models import MODEL_BUILDERS
from captioning.models.retrieval_captioner import RetrievalCaptioner


class RetrievalCaptionerTests(unittest.TestCase):
    """Verify leakage controls, caption-only supervision and frozen model adaptation."""

    def setUp(self):
        """Create tiny local configurations without downloading any model assets."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.tokenizer = {"name": "fixture", "type": "hf"}
        self.payload = {
            "metadata": {"version": 1, "clip_name": "fixture", "tokenizer": self.tokenizer,
                         "split_set": {"name": "fixture"}},
            "records": [{"annotation_id": i, "image_id": image_id, "caption": f"caption {i}",
                         "token_ids": [7 + i] * (i + 1)}
                        for i, image_id in enumerate([10, 10, 20, 30])],
            "embeddings": torch.tensor([[1., 0., 0., 0.], [1., .1, 0., 0.],
                                         [0., 1., 0., 0.], [0., 0., 1., 0.]]),
        }
        self.settings = {
            "vocabulary_size": 32,
            "token_ids": {"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2},
            "prompt_tokens": {"start": [3], "separator": [4], "end": [5], "no_retrieval": [6]},
            "tokenizer_config": self.tokenizer, "clip_name": "fixture", "retrieval_k": 1,
            "retrieval_caption_length": 4, "max_length": 8, "image_size": 16,
            "pretrained_lm": False,
            "lm_config": {"model_type": "gpt2", "vocab_size": 32, "n_embd": 16,
                          "n_head": 2, "n_layer": 2, "n_positions": 64,
                          "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
                          "resid_pdrop": 0., "embd_pdrop": 0., "attn_pdrop": 0.},
            "pretrained_clip": False,
            "clip_config": {"hidden_size": 16, "intermediate_size": 32,
                            "num_hidden_layers": 1, "num_attention_heads": 2,
                            "image_size": 16, "patch_size": 8, "projection_dim": 4},
        }
        self.batch = {"images": torch.randn(2, 3, 16, 16), "image_ids": [10, 20],
                      "tokens": torch.tensor([[1, 12, 2, 0, 0], [1, 13, 14, 15, 2]])}

    def model(self, **overrides):
        """Build the complete registered model around native tiny transformer blocks.

        Args:
            overrides: Constructor overrides for controls and invalid configurations.

        Returns:
            Complete CPU caption model.
        """
        return RetrievalCaptioner(**{**self.settings, "index": CaptionIndex(self.payload), **overrides})

    def test_retrieval_excludes_all_captions_of_query_image(self):
        """Exclude both captions belonging to image 10, rather than only a matching row."""
        index = CaptionIndex(self.payload)
        query = torch.tensor([[1., 0., 0., 0.]])
        result = index.search(query, 2, [10])[0]
        self.assertEqual({tuple(row) for row in result}, {(9, 9, 9), (10, 10, 10, 10)})
        with self.assertRaisesRegex(ValueError, "Not enough"):
            index.search(query, 3, [10])
        self.assertEqual(index.state_dict(), {})

    def test_loss_is_native_gpt2_loss_over_caption_tokens_only(self):
        """Mask the complete retrieval prompt and PAD; preserve EOS supervision."""
        model = self.model().eval()
        outputs = model.forward_train(self.batch)
        self.assertEqual(tuple(outputs["logits"].shape), (2, 4, 32))
        torch.testing.assert_close(outputs["targets"], self.batch["tokens"][:, 1:])
        visual, queries = model.backbone.encode_images(self.batch["images"])
        prompt, mask = model._prompt(queries, self.batch["image_ids"])
        captions = self.batch["tokens"][:, 1:]
        full_ids = torch.cat((prompt, captions), dim=1)
        full_mask = torch.cat((mask, captions.ne(0)), dim=1)
        labels = torch.cat((torch.full_like(prompt, -100), captions.masked_fill(captions.eq(0), -100)), dim=1)
        native = model.language_model(input_ids=full_ids, attention_mask=full_mask,
                                      position_ids=(full_mask.cumsum(-1) - 1).clamp_min(0),
                                      encoder_hidden_states=visual, labels=labels, use_cache=False)
        actual = F.cross_entropy(outputs["logits"].reshape(-1, 32),
                                 outputs["targets"].reshape(-1), ignore_index=0)
        torch.testing.assert_close(actual, native.loss)

    def test_only_new_attention_and_norm_receive_gradients(self):
        """Keep pretrained blocks frozen while gradients cross the frozen language layers."""
        model = self.model().train()
        outputs = model.forward_train(self.batch)
        loss = F.cross_entropy(outputs["logits"].reshape(-1, 32),
                               outputs["targets"].reshape(-1), ignore_index=0)
        loss.backward()
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(trainable)
        for name, parameter in model.named_parameters():
            adapter = ".crossattention." in name or ".ln_cross_attn." in name
            self.assertEqual(parameter.requires_grad, adapter, name)
            self.assertEqual(parameter.grad is not None, adapter, name)
        self.assertFalse(model.backbone.training)
        self.assertFalse(model.language_model.training)
        self.assertTrue(model.language_model.transformer.h[0].crossattention.training)
        self.assertEqual(model.language_model.transformer.h[0].crossattention.head_dim, 2)
        grouped = [p for g in model.optimizer_groups(1e-4, 1e-5) for p in g["params"]]
        self.assertEqual({id(p) for p in grouped}, {id(p) for p in model.parameters() if p.requires_grad})

    def test_scratch_lm_is_trainable_fp32_and_retained_in_checkpoints(self):
        """Train the full random decoder while retaining a frozen vision encoder."""
        model = self.model(train_lm=True).train()
        outputs = model.forward_train(self.batch)
        F.cross_entropy(outputs["logits"].flatten(0, 1),
                        outputs["targets"].flatten(), ignore_index=0).backward()
        embedding = model.language_model.get_input_embeddings().weight
        self.assertEqual(embedding.dtype, torch.float32)
        self.assertIsNotNone(embedding.grad)
        self.assertTrue(model.language_model.training)
        self.assertFalse(model.backbone.training)
        model.configuration["pretrained_lm"] = True
        self.assertTrue(any(key.endswith("wte.weight") for key in model.checkpoint_state()))

    def test_image_index_retrieves_distinct_images_and_excludes_query(self):
        """Store one visual vector per image while retaining every train annotation."""
        payload = copy.deepcopy(self.payload)
        ids = list(dict.fromkeys(row["image_id"] for row in payload["records"]))
        first = [next(i for i, row in enumerate(payload["records"]) if row["image_id"] == image_id)
                 for image_id in ids]
        payload["embeddings"] = payload["embeddings"][first]
        payload["embedding_image_ids"] = ids
        index = CaptionIndex(payload)
        neighbors = index.search_records(torch.tensor([[1., 0., 0., 0.]]), 2, [10])[0]
        self.assertEqual(len({row["image_id"] for row in neighbors}), 2)
        self.assertNotIn(10, {row["image_id"] for row in neighbors})
        self.assertEqual(len(index.records), len(self.payload["records"]))

    def test_generation_uses_cache_and_returns_no_prompt_or_reference(self):
        """Compare cached and uncached greedy generation with varying prompt lengths."""
        model = self.model().eval()
        visual, queries = model.backbone.encode_images(self.batch["images"])
        prompt, mask = model._prompt(queries, self.batch["image_ids"])
        with torch.no_grad():
            expected = model.language_model.generate(
                input_ids=prompt, attention_mask=mask, encoder_hidden_states=visual,
                max_new_tokens=7, use_cache=False, do_sample=False, **self.settings["token_ids"])
            actual = model.generate_batch(self.batch["images"], self.batch["image_ids"])
        torch.testing.assert_close(actual[:, 1:], expected[:, prompt.shape[1]:])
        self.assertTrue(actual[:, 0].eq(1).all())
        # Padding a shorter prompt beside another image must not change its caption.
        for i in range(2):
            single = model.generate(self.batch["images"][i:i + 1], self.batch["image_ids"][i:i + 1])
            torch.testing.assert_close(single[0], actual[i, :single.shape[1]])

    def test_random_model_checkpoint_roundtrip_and_adapter_only_pretrained_state(self):
        """Retain random controls, omit only native pretrained weights and all index vectors."""
        model = self.model().eval()
        checkpoint = {"model": copy.deepcopy(model.checkpoint_state()),
                      "metadata": {"model_config": copy.deepcopy(model.configuration)}}
        restored = self.model().eval()
        restored.load_weights(checkpoint)
        torch.testing.assert_close(restored.forward_train(self.batch)["logits"],
                                   model.forward_train(self.batch)["logits"])
        self.assertFalse(any(key.startswith("index.") for key in checkpoint["model"]))
        model.configuration.update(pretrained_lm=True, pretrained_clip=True)
        weights = model.checkpoint_state()
        self.assertTrue(weights)
        self.assertTrue(all(".crossattention." in key or ".ln_cross_attn." in key for key in weights))
        del checkpoint["model"][next(key for key in weights)]
        with self.assertRaises(RuntimeError):
            restored.load_weights(checkpoint)

    def test_no_retrieval_control_and_missing_training_identity(self):
        """Support k=0 without an index, while rejecting unidentifiable retrieval training."""
        baseline = self.model(retrieval_k=0, index=None)
        self.assertEqual(baseline.forward_train(self.batch)["logits"].shape, (2, 4, 32))
        with self.assertRaisesRegex(ValueError, "image IDs"):
            self.model().forward_train({k: v for k, v in self.batch.items() if k != "image_ids"})
        self.assertIs(MODEL_BUILDERS["D0"], RetrievalCaptioner)

    def test_shared_training_epoch_accepts_retrieval_image_ids(self):
        """Use standard DataLoader batches and the existing trainer without a D0 loop."""
        from functools import partial
        from captioning.data.dataset import collate_captions
        from captioning.engine.trainer import train_one_epoch
        from captioning.losses import CaptionCrossEntropy

        model = self.model()
        rows = [(self.batch["images"][i], tokens[tokens.ne(0)], image_id)
                for i, (tokens, image_id) in enumerate(zip(self.batch["tokens"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2,
                          collate_fn=partial(collate_captions, pad_token_id=0))
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=1,
                                  lr=1e-3, log_interval_seconds=300)
        before = model.language_model.transformer.h[0].crossattention.query.weight.detach().clone()
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, CaptionCrossEntropy(),
                                     torch.device("cpu"), options, 0)
        self.assertEqual(result["step"], 1)
        self.assertFalse(torch.equal(before, model.language_model.transformer.h[0].crossattention.query.weight))

    def test_cli_model_defaults_preserve_existing_conditions(self):
        """Resolve frozen GPT-2 for D0 and keep the existing A/B training policies."""
        from captioning.cli import main

        for candidate, lm, frozen in (("D0", "gpt2", True),
                                       ("A", "facebook/opt-125m", False),
                                       ("B", "facebook/opt-125m", False)):
            with patch.object(sys, "argv", ["run.py", "train", "--model", candidate, "--name", "fixture"]), \
                    patch("captioning.cli.train") as train:
                main(Path("fixture"))
                options = train.call_args.args[0]
                self.assertEqual(options.lm_name, lm)
                self.assertTrue(options.train_lm)
                self.assertFalse(options.pretrained_lm)
                self.assertEqual(options.train_backbone, not frozen)
                if candidate == "D0":
                    self.assertEqual(options.tokenizer, "hf")
                    self.assertEqual(options.tokenizer_name, "gpt2")

    def test_build_index_encodes_only_supplied_train_rows_and_reuses_artifact(self):
        """Exercise index creation with a tiny native CLIP text model and local tokenizer."""
        from transformers import CLIPTextConfig, CLIPTextModelWithProjection, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models, pre_tokenizers
        from captioning.data.retrieval import build_caption_index

        backend = Tokenizer(models.WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2,
                                              "<unk>": 3, "caption": 4, "0": 5, "1": 6,
                                              "2": 7, "3": 8}, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        native = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                        bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")
        encoder = CLIPTextModelWithProjection(CLIPTextConfig(
            vocab_size=9, hidden_size=16, intermediate_size=32, projection_dim=4,
            num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=16,
            bos_token_id=1, eos_token_id=2, pad_token_id=0))
        rows = [{"id": r["annotation_id"], "image_id": r["image_id"], "caption": r["caption"]}
                for r in self.payload["records"]]
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path("vision_language/101_image_captioning/data/index.pt"),
                                   batch_size=2, split_set="fixture", lm_name="fixture", clip_name="fixture",
                                   device="cpu", max_vram_gib=1, reserve_free_gib=0, cpu_threads=1)
            with patch("captioning.data.retrieval.ROOT", Path(tmp)), \
                    patch("captioning.data.retrieval.load_split_set", return_value={"name": "fixture"}), \
                    patch("captioning.data.retrieval.provenance", return_value={"name": "fixture"}), \
                    patch("captioning.data.retrieval.training_records", return_value=rows), \
                    patch("transformers.AutoTokenizer.from_pretrained", return_value=native), \
                    patch("transformers.CLIPTextModelWithProjection.from_pretrained", return_value=encoder), \
                    patch("vision_language.lib_common.runtime.log_event"):
                build_caption_index(args)
                payload = torch.load(Path(tmp) / args.output, weights_only=True)
                index = CaptionIndex.load(args.output, "fixture", payload["metadata"]["tokenizer"])
                self.assertEqual(tuple(index.embeddings.shape), (4, 4))
                self.assertEqual(payload["embeddings"].dtype, torch.float16)
                self.assertEqual([r["annotation_id"] for r in index.records], [0, 1, 2, 3])
                with self.assertRaises(FileExistsError):
                    build_caption_index(args)

    def test_image_index_builder_never_loads_a_text_encoder(self):
        """Build one vector per train image and preserve all train caption records."""
        from PIL import Image
        from captioning.data.retrieval import build_caption_index
        from captioning.models.blocks.backbone.clip_backbone import CLIPBackbone

        rows = [{"id": r["annotation_id"], "image_id": r["image_id"], "caption": r["caption"]}
                for r in self.payload["records"]]
        image_ids = sorted({row["image_id"] for row in rows})
        backbone = CLIPBackbone("fixture", 16, False, self.settings["clip_config"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "datasets/coco/annotations/captions_train.json"
            reference.parent.mkdir(parents=True)
            image_rows = []
            for image_id in image_ids:
                name = f"{image_id}.png"
                Image.new("RGB", (16, 16), color=(image_id, 0, 0)).save(reference.parent.parent / name)
                image_rows.append({"id": image_id, "file_name": name})
            reference.write_text(json.dumps({"images": image_rows, "annotations": rows}))
            definition = {"name": "fixture", "image_ids": {"train": image_ids},
                          "splits": {"train": {"reference": str(reference.relative_to(root))}}}
            args = SimpleNamespace(output=Path("vision_language/101_image_captioning/index.pt"),
                                   embedding_modality="image", image_size=16, image_workers=0,
                                   batch_size=2, split_set="fixture", lm_name="fixture", clip_name="fixture",
                                   device="cpu", max_vram_gib=1, reserve_free_gib=0, cpu_threads=1)
            tokenizer = SimpleNamespace(configuration=self.tokenizer, pad_token_id=0,
                                        encode=lambda text, length: [1, 3, 2],
                                        backend=SimpleNamespace(encode=lambda text, **kwargs: [3]))
            with patch("captioning.data.retrieval.ROOT", root), \
                    patch("captioning.data.retrieval.load_split_set", return_value=definition), \
                    patch("captioning.data.retrieval.provenance", return_value={"name": "fixture"}), \
                    patch("captioning.data.retrieval.PretrainedTokenizer", return_value=tokenizer), \
                    patch("captioning.models.blocks.backbone.clip_backbone.CLIPBackbone", return_value=backbone), \
                    patch("transformers.CLIPTextModelWithProjection.from_pretrained", side_effect=AssertionError), \
                    patch("vision_language.lib_common.runtime.log_event"):
                build_caption_index(args)
            payload = torch.load(root / args.output, weights_only=True)
            self.assertEqual(len(payload["embeddings"]), len(image_ids))
            self.assertEqual(len(payload["records"]), len(rows))
            self.assertEqual(payload["metadata"]["embedding_modality"], "image")

    def test_index_loader_rejects_changed_or_nontraining_annotations(self):
        """Require exact train coverage and matching split/model/tokenizer provenance."""
        definition = {"name": "fixture"}
        rows = [{"id": r["annotation_id"], "image_id": r["image_id"], "caption": r["caption"]}
                for r in self.payload["records"]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.pt"
            with patch("captioning.data.retrieval.ROOT", Path(tmp)), \
                    patch("captioning.data.retrieval.load_split_set", return_value=definition), \
                    patch("captioning.data.retrieval.provenance", return_value={"name": "fixture"}), \
                    patch("captioning.data.retrieval.training_records", return_value=rows):
                torch.save(self.payload, path)
                CaptionIndex.load(Path("index.pt"), "fixture", self.tokenizer)
                for field, value in (("image_id", 999), ("annotation_id", 999), ("caption", "test reference")):
                    bad = copy.deepcopy(self.payload)
                    bad["records"][0][field] = value
                    torch.save(bad, path)
                    with self.assertRaisesRegex(ValueError, "non-training"):
                        CaptionIndex.load(Path("index.pt"), "fixture", self.tokenizer)
                torch.save(self.payload, path)
                with self.assertRaisesRegex(ValueError, "hash"):
                    CaptionIndex.load(Path("index.pt"), "fixture", self.tokenizer, "changed")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    CaptionIndex.load(Path("index.pt"), "another-clip", self.tokenizer)


if __name__ == "__main__":
    unittest.main()
