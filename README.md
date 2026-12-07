# Can a Small VLM Verify Few-Shot Synthetic Images?

A pilot study on filtering synthetic training images with a small vision-language model (VLM).

Stable Diffusion is fine-tuned on 5 photos per bird class and used to generate more images. A fine-tuned SmolVLM2 "critic" then checks each image for the colours that its class should have. The question is whether keeping only the best-scoring images improves few-shot classification.

## Research questions

1. Can LoRA fine-tuning make a 500M-parameter VLM better at verifying bird colour attributes?
2. Does this ability carry over to classes the critic was not fine-tuned on?
3. Is filtering synthetic images with the critic better than CLIP filtering or random selection?

## Pipeline

1. Split CUB-200-2011 into 10 **novel** classes and 190 **base** classes.
2. Fine-tune the critic with LoRA on base-class training photos only.
3. Fine-tune Stable Diffusion with LoRA on 50 real photos (5 per novel class).
4. Generate 40 images per novel class (400 in total).
5. Score each image with the critic and with CLIP.
6. Train a classifier on the real photos plus selected synthetic images, and test it on 298 real photos.

**Novel classes:** Rusty Blackbird, Anna Hummingbird, Gray Kingbird, Ovenbird, American Pipit, White-necked Raven, Henslow Sparrow, Lincoln Sparrow, Vesper Sparrow, Carolina Wren.

## Setup

| Component | Details |
|---|---|
| Dataset | [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), 239 colour attributes, labels with certainty 3 or 4 |
| Critic | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |
| Critic LoRA | Rank 16, alpha 32, language model only (vision tower frozen), 8.68M trainable parameters |
| Critic training | 6,000 balanced yes/no pairs, 2 epochs, batch size 16, learning rate 2e-4 |
| Generator | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Generator LoRA | UNet attention, rank 8, 600 steps, batch size 2, learning rate 1e-4, 512 × 512 |
| Generation | 25 inference steps, guidance scale 7.5 |
| CLIP baseline | `openai/clip-vit-base-patch32` |
| Classifier | ImageNet ResNet-18 features with logistic regression (C = 10) |
| Seed | 0 |

## Scoring

**Critic score:** mean P(yes) over up to 6 typical colour attributes of the class, minus mean P(yes) over matching hard negatives (colours of the same body parts that the class rarely or never has). P(yes) is computed from `logit(yes) - logit(no)` at the first answer token.

**CLIP score:** cosine similarity between the image and its caption, `a photo of a <class name>, a type of bird`.

Each filter keeps the same number of images, 20 per class, so the comparison is fair.

## Results

### Attribute verification on real images (600 pairs per set)

| Critic | Base-class accuracy | Base-class AUROC | Novel-class accuracy | Novel-class AUROC |
|---|---|---|---|---|
| Zero-shot | 0.687 | 0.790 | 0.705 | 0.762 |
| Fine-tuned | **0.847** | **0.921** | **0.810** | **0.892** |

Fine-tuning improved the critic clearly, including on novel classes it was not fine-tuned on.

### Few-shot classification (298 real test images, 10 classes, chance = 0.100)

| Training data | Synthetic images | Accuracy | 95% CI |
|---|---|---|---|
| Real only | 0 | **0.765** | 0.715 – 0.812 |
| + all synthetic | 400 | 0.748 | 0.698 – 0.795 |
| + random | 200 | 0.740 | 0.694 – 0.784 |
| + CLIP top | 200 | 0.745 | 0.698 – 0.792 |
| + CLIP worst | 200 | 0.725 | 0.674 – 0.772 |
| + critic top | 200 | 0.742 | 0.691 – 0.789 |
| + critic worst | 200 | 0.732 | 0.681 – 0.782 |

The random row is the mean of 5 draws. Confidence intervals come from bootstrapping the test images.

### Findings

- **Synthetic images did not improve accuracy.** Training on real photos alone gave the highest point estimate.
- **The critic filter showed no advantage** over CLIP filtering or random selection.
- **All confidence intervals overlap widely**, so this run gives no evidence of a difference between conditions.
- **Critic and CLIP scores are almost unrelated** (Spearman correlation -0.093). This shows that they rank images differently, not which ranking is better.

In short, better attribute verification on real images did not translate into a measurable downstream gain here.

## How to run

1. Open `ProjectB_Attribute_Critic_CUB.ipynb` in Google Colab.
2. Select a **T4 GPU** runtime.
3. Run the cells from top to bottom. If Colab asks for a restart after the install cell, restart and continue from the next cell.

The notebook downloads CUB-200-2011 (about 1.1 GB). If the download fails, upload `CUB_200_2011.tgz` yourself and set `CFG["CUB_TGZ_PATH"]`.

To check the pipeline quickly first, set `SMOKE = True` in the configuration cell.

Approximate times in the saved run: critic training 17 minutes, generator training 8 minutes, critic scoring 7 minutes. Downloads, evaluation and image generation take additional time.

Main dependencies: `transformers==5.26.0`, `peft==0.22.0`, `diffusers==0.43.0`, plus `torch`, `torchvision`, `accelerate`, `num2words`, `scikit-learn`, `scipy`, `pandas` and `matplotlib`.

## Limitations

- **The critic has not been validated on synthetic images.** The manual labelling step is not yet done.
- One set of 5 shots, one generation run and one seed: this is a pilot.
- The test set is small (298 images).
- The generator uses only the class name as its caption.
- Only colour attributes are checked, not shape, size or overall realism.
- "Novel" refers to critic fine-tuning. The pretrained models may have seen these species.
- CUB and ImageNet are known to overlap, which may affect the ResNet-18 features.

## Next steps

1. Label the 100 sampled images using `results/manual_check_template.csv` (1 = plausible bird with the class's main colours, 0 = not).
2. Save the file as `manual_check_labels.csv` and run the evaluation cell to compare critic and CLIP scores with human judgement.
3. Repeat with several seeds, shot sets and class splits.
4. Compare conditions with a paired test on the same test images.

## Output files

All outputs are written to `results/` and zipped as `results.zip`.

| File | Content |
|---|---|
| `critic_lora/` | Fine-tuned critic adapter |
| `critic_eval.csv` | Critic accuracy and AUROC |
| `synthetic/`, `synthetic_paths.json` | Generated images and their paths |
| `synthetic_scores.csv` | Critic and CLIP score per image |
| `downstream.csv` | Classification results |
| `real_vs_synthetic.png` | Real and generated examples |
| `summary.png` | Summary plots |
| `critic_best_worst.png` | Highest and lowest scored examples |
| `manual_check_*.png`, `manual_check_template.csv` | Human-labelling material |
