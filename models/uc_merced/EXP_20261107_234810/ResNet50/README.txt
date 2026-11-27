AEROVISION AI - TRAINED MODEL ARTIFACT
==================================================
Architecture:   ResNet50
Dataset:        uc_merced
Experiment ID:  EXP_20261107_234810
Best Epoch:     16
Best Val Acc:   99.37%
File Size:      90.15 MB
Checksum:       2796862c75c6878c552a59f20495c846ee3c1eeec2c4a23e6275ebb3af09cf20

How to Load:
  from ml.models import build_model
  model = build_model('ResNet50', num_classes=21, pretrained=False)
  model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
  model.eval()
