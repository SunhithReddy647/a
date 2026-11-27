AEROVISION AI - TRAINED MODEL ARTIFACT
==================================================
Architecture:   EfficientNet-B0
Dataset:        uc_merced
Experiment ID:  EXP_20261107_234810
Best Epoch:     19
Best Val Acc:   99.05%
File Size:      15.68 MB
Checksum:       dfd5f0f065e60306095a1b3059936d58fa7d5afd6f2d0df4e729d6fbea279b4d

How to Load:
  from ml.models import build_model
  model = build_model('EfficientNet-B0', num_classes=21, pretrained=False)
  model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
  model.eval()
