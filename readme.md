# NMA NeXt: New Mask Attention ConvNeXt
## train our model
```
python e6_train_net_eva_eso_allcenter_ra_features.py --fold 1 --gpu 2
python e7_train_swintransformer_eva_eso_allcenter.py --fold 1 --gpu 4
python e8_train_simplevit_eva_eso_allcenter.py --fold 1 --gpu 4
python e9_train_resnet_eva_eso_allcenter.py --fold 1 --gpu 4
```
## test in testset
```
python e10_test_all_folds.py
```
