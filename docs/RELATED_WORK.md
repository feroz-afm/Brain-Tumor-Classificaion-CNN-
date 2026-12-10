# Related Work

## Brain tumor MRI classification
- Cheng, J. et al. (2015). *Enhanced performance of brain tumor classification via tumor region augmentation and partition.* PLoS ONE 10(10). Introduced the widely used figshare T1-CE dataset (glioma, meningioma, pituitary).
- Swati, Z. N. K. et al. (2019). *Brain tumor classification for MR images using transfer learning and fine-tuning.* Computerized Medical Imaging and Graphics, 75.
- Deepak, S. & Ameer, P. M. (2019). *Brain tumor classification using deep CNN features via transfer learning.* Computers in Biology and Medicine, 111.
- Louis, D. N. et al. (2021). *The 2021 WHO Classification of Tumors of the Central Nervous System: a summary.* Neuro-Oncology, 23(8). The clinical taxonomy behind the class labels.

## CNN building blocks
- LeCun, Y. et al. (1998). *Gradient-based learning applied to document recognition.* Proc. IEEE.
- Krizhevsky, A., Sutskever, I. & Hinton, G. (2012). *ImageNet classification with deep convolutional neural networks.* NeurIPS.
- Simonyan, K. & Zisserman, A. (2015). *Very deep convolutional networks for large-scale image recognition.* ICLR. (Stacked 3×3 convolutions, as used here.)
- Srivastava, N. et al. (2014). *Dropout: a simple way to prevent neural networks from overfitting.* JMLR 15.
- Kingma, D. P. & Ba, J. (2015). *Adam: a method for stochastic optimization.* ICLR.
- He, K. et al. (2016). *Deep residual learning for image recognition.* CVPR. (A natural next step for transfer learning.)

## How this project relates
This repository is a **from-scratch CNN baseline** on the Kaggle 4-class dataset. Most published work gets higher accuracy with **transfer learning** (VGG, ResNet, EfficientNet pre-trained on ImageNet) and with stricter patient-level splits. Those are the planned next steps listed in the README.
