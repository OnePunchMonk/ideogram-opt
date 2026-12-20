# Qualitative results

Same seed, same prompt, baseline (all flags off) vs each config. Images are in `docs/diagrams/`.

## What holds
- Layout, main subjects, and lettering survive every lossy config on every prompt tested.
- Lossless-only (five flags) is pixel-identical (max diff 0) on all eight detailed prompts.

## What changes
- Fine detail, edges and colour tone shift across the image. The change is not localised to one region.
- On the short prompts, the lossy flags change 35–60% of pixels. On detailed prompts, all-on changes 61–97%.
- PSNR overstates the change on flat-colour art: the poster prompt reads 17.6 dB but looks close to baseline.

## Where the change lands
`lossy_crops.png` shows the worst 64 px block on two prompts. The fox prompt's distant treeline shifts. The shopfront prompt's door frame and cornice shift; the sign text does not.

## Model artifacts (present in baseline too)
- The chalkboard sign in the shopfront prompt is illegible in every config, baseline included.
- The poster prompt's checkerboard background appears in baseline, so it comes from the model, not the flags.

## Images
- `eval_grid_1.png`: shopfront, recipe card, poster, mountain scene.
- `eval_grid_2.png`: product label, crowd, menu board, interior.
- `lossy_crops.png`: zoomed worst-block crops with absolute difference.
- `qualitative_grid.png`: earlier fox and sign prompts.
- `qualitative_fp8_fused.png`: fox and a sign prompt ("OPEN LATE"), reference vs `fp8_fused_mlp` vs `fp8_fused_mlp` + compile. Seed 0, RTX PRO 6000, 1024². Composition and the sign text hold in all three; fine texture differs (96–98% of pixels change). Single seed, two prompts, judged by eye.
- `prepost_4prompts.png`: before (all flags off) vs after (seven flags + `fp8_fused_mlp` + `compile_transformer`) with a difference map, four prompts. Seed 0, RTX PRO 6000, 1024². Times 4.7-4.8 s to 2.23-2.24 s. Text holds; layout and fine detail can shift. Single seed.
