window.DASH_DATA = {
 "classes": [
  "Clear sky",
  "Cumulonimbus / Nimbostratus",
  "Cumulus",
  "Stratocumulus / Altostratus",
  "Stratus",
  "Cirrostratus / Cirrus",
  "Altocumulus / Cirrocumulus"
 ],
 "best": "a_rotaug",
 "holdout_n": 277,
 "experiments": [
  {
   "name": "a_logreg",
   "label": "ConvNeXt 224px, 4 rotations",
   "f1": 0.9048
  },
  {
   "name": "a_rotaug",
   "label": "ConvNeXt 224px, rotations as training samples",
   "f1": 0.9113
  },
  {
   "name": "a_convnext384",
   "label": "ConvNeXt 384px",
   "f1": 0.8814
  },
  {
   "name": "a_dinov2",
   "label": "DINOv2 ViT-B 224px",
   "f1": 0.8689
  },
  {
   "name": "b_convnext_tiny_384",
   "label": "B: fine-tuned ConvNeXt-Tiny 384px",
   "f1": 0.9057
  },
  {
   "name": "ens_logreg_dinov2",
   "label": "Ensemble 0.7 ConvNeXt + 0.3 DINOv2 (weights chosen on holdout)",
   "f1": 0.9232
  },
  {
   "name": "ens_a_b",
   "label": "Ensemble A + B (0.5 a_rotaug + 0.5 b_convnext_tiny_384)",
   "f1": 0.9225
  }
 ],
 "per_class_f1": {
  "a_logreg": [
   0.967,
   0.8462,
   0.913,
   0.9312,
   0.8791,
   0.9398,
   0.8571
  ],
  "a_rotaug": [
   0.9565,
   0.8462,
   0.913,
   0.9424,
   0.9011,
   0.9398,
   0.88
  ],
  "a_convnext384": [
   0.9362,
   0.8,
   0.8696,
   0.9348,
   0.8864,
   0.9157,
   0.8276
  ],
  "a_dinov2": [
   0.9333,
   0.7692,
   0.902,
   0.9149,
   0.8387,
   0.8354,
   0.8889
  ],
  "b_convnext_tiny_384": [
   0.967,
   0.75,
   0.9167,
   0.963,
   0.8913,
   0.9286,
   0.9231
  ]
 },
 "confusion": {
  "model": "a_rotaug",
  "matrix": [
   [
    44,
    0,
    0,
    0,
    0,
    1,
    0
   ],
   [
    0,
    11,
    0,
    0,
    2,
    0,
    0
   ],
   [
    1,
    0,
    21,
    1,
    0,
    1,
    0
   ],
   [
    0,
    1,
    0,
    90,
    5,
    0,
    2
   ],
   [
    0,
    1,
    0,
    1,
    41,
    0,
    0
   ],
   [
    2,
    0,
    1,
    0,
    0,
    39,
    0
   ],
   [
    0,
    0,
    0,
    1,
    0,
    0,
    11
   ]
  ]
 },
 "distribution": {
  "train": [
   0.1615,
   0.0463,
   0.0854,
   0.3555,
   0.1564,
   0.1513,
   0.0434
  ],
  "hidden_pred": [
   0.1705,
   0.0455,
   0.0909,
   0.3409,
   0.1534,
   0.1534,
   0.0455
  ],
  "train_counts": [
   223,
   64,
   118,
   491,
   216,
   209,
   60
  ]
 },
 "rotation": {
  "No rotation": 0.8787,
  "No rotation, test image rotated 90\u00b0": 0.8139,
  "Mean of 2 rotations": 0.8731,
  "Mean of 4 rotations": 0.9048
 },
 "leaderboard": {
  "validation_macro_f1": 93.67,
  "rank": 6,
  "teams": 12,
  "as_of": "15:16"
 }
};
