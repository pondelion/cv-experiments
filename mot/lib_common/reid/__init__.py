"""追跡の中の ReID(見た目の特徴)の評価と学習(mot/exp00201)。

    data.py           正解の物体(評価・学習の切り出しの決まり)
    crops.py          切り出しの保存・読み込み・Dataset
    features.py       学習なしの DINOv3 の特徴・切り出しの特徴の計算
    metrics.py        Rank-k・mAP・mINP
    evaluate.py       評価の決まり(役のセット・gap・最良の重みを選ぶ値)
    pair_sampling.py  学習の組の候補(正例・負例)と、フレームの単位の sampler
    train.py          共通の学習のループ(方式ごとの組み立て・early stop・記録)
    models/           SBS・残差の MLP の head
    losses/           triplet・フレームの単位の InfoNCE
"""
