# Datasets

Place datasets here using the paired layout below (matches the GridFormer
Snow100K release). Pairs are matched by file name.

```
datasets/
  Snow100K/
    train/
      gt/          # clean ground-truth images
      synthetic/   # snowy (degraded) images, same file names as gt
      mask/        # (optional) snow masks
  Snow100K-S/      # small-snow test split
    gt/  synthetic/
  Snow100K-M/  Snow100K-L/      # medium / large splits
  CSD/Test/        gt/ synthetic/
  SRRS/Test/       gt/ synthetic/
  RealSnow/        synthetic/    # real captures, often no GT (use --no_gt)
```

Snow100K: https://sites.google.com/view/yunfuliu/desnownet
CSD / SRRS: see the HDCW-Net and JSTASR papers respectively.
