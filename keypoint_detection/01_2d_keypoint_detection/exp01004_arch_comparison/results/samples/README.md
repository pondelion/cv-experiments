# 予測の見本（全条件）

全条件で同じ test 6 枚（seed 0 で無作為抽出）。各画像は左が正解、右が予測。

- 正解の塗りつぶし点は見える点、白抜き点は隠れた点。位置が未登録の点と接続線は正解・予測の両方で省略
- 色は 1 枚の中で人物を区別するだけで、正解と予測の対応は示さない
- 切り出し方式は正解 bbox を入力し、予測の確信度で点を除外しない。一体型（P13・P16・R1）は画像全体を入力し、表示だけ人物の確信度 0.25 以上に絞る（AP の計算には使っていない）

## O1

`plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## O2

`plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## O3

`coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## O4

`offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## O5

`graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P1

`deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P10

`rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P11

`structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P12

`dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P13

`instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300`

<img src="instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300/test/000000035682.jpg" width="49%">
<img src="instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300/test/000000263068.jpg" width="49%">
<img src="instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300/test/000000392722.jpg" width="49%">
<img src="instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300/test/000000425702.jpg" width="49%">
<img src="instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300/test/000000484893.jpg" width="49%">
<img src="instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300/test/000000511999.jpg" width="49%">

## P14a

`multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P14b

`teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P15

`spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P16

`yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100`

<img src="yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000511999.jpg" width="49%">

## P17

`dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P2a

`unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P2b

`unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P3

`simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P4

`simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P5

`spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P6

`probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P7

`mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P8

`integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## P9

`dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100`

<img src="dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000511999.jpg" width="49%">

## R1

`yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100`

<img src="yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000511999.jpg" width="49%">

## R2

`yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100`

<img src="yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000035682.jpg" width="49%">
<img src="yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000263068.jpg" width="49%">
<img src="yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000392722.jpg" width="49%">
<img src="yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000425702.jpg" width="49%">
<img src="yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000484893.jpg" width="49%">
<img src="yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/test/000000511999.jpg" width="49%">
