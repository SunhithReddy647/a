AEROVISION AI - TRAINED MODEL ARTIFACT
==================================================
Architecture:   VGG16
Dataset:        uc_merced
Experiment ID:  EXP_20261107_234810
Best Epoch:     11
Best Val Acc:   98.41%
File Size:      512.5 MB
Checksum:       701d99f300939a8ad0f02cdf7e4313fd7c70ccb8231c9d722322fb84fb8d6e8c

How to Load:
  from ml.models import build_model
  model = build_model('VGG16', num_classes=21, pretrained=False)
  model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
  model.eval()
