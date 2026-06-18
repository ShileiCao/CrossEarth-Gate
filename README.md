<p align="center">
  <h1 align="center"><img src="assets/logo.png" alt="CrossEarth-Gate Logo" width="35" style="vertical-align: middle; margin-right: 10px"/>[CVPR 2026] CrossEarth-Gate: Fisher-Guided Adaptive Tuning Engine for Efficient Adaptation of Cross-Domain Remote Sensing Semantic Segmentation</h1>


<div align="center">
  <img src="assets/motivation.png" width="100%"/>
</div>



## 🛠️ Requirements

- Python >= 3.8
- PyTorch >= 1.10
- CUDA >= 11.0 (if using GPU)
- Other dependencies in `requirements.txt`

## 🚀 Installation


```bash
# cd the repo
cd CrossEarth-Gate

# Create virtual environment
conda create -n crossearth-gate python=3.9 -y

conda activate crossearth-gate

# Install PyTorch according to your own CUDA version
pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu121


# Install other dependencies
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
pip install "mmsegmentation>=1.0.0"
pip install "mmdet>=3.0.0"
pip install xformers=='0.0.23'
pip install -r requirements.txt
pip install future tensorboard
```

## 📂 Dataset Preparation

- For Domain Generalization (DG) benchmarks, please follow [CrossEarth](https://github.com/VisionXLab/CrossEarth) to download and process the CASID, Potsdam and RescuNet datasets.
- For Domain Adaptation (DA) benchmarks, please follow [Earth-Adapter](https://github.com/VisionXLab/Earth-Adapter) to download and process the LoveDA, ISPRS Potsdam, ISPRS Vaihingen datasets. 
- Construct the data as follows:

```bash
CrossEarth-Gate/
|-- data/
|---|--- casid_eng
|---|--- rescuenet
|---|--- Potsdam_rescue
|---|--- loveda_uda
|---|--- potsdamRGB
|---|--- vaihingen
```

## 🔥 Usage
- If you encounter a version mismatch of mmseg or mmdet during use, such as an error such as ``xxx<=mmcv<xxx``, please modify it directly in ``__init__.py``(in mmseg and mmdet) and change it to ``xxx<=mmcv<=xxx``.

### Evaluation
- Down the `dinov2_converted.pth` model from |[Baidu Cloud](https://pan.baidu.com/s/1vZm9VvSgRmPeXfu-21nudA?pwd=ys74)|[Hugging Face](https://huggingface.co/wsdwJohn1231/Earth-Adapter)|[Google Drive](https://drive.google.com/drive/folders/1UnOOYtGV6jJi39TSnzsPowZK5z-CdZ8K?usp=sharing)|,put the `dinov2_converted.pth` in the `checkpoints` folder, which is already preprocessed by Earth-Adapter.
- The checkpoints of all benchmarks can be downloaded from [checkpoints](https://drive.google.com/file/d/1kttgCkPi5yy383upm6Hte9FnUqVcxNgD/view?usp=sharing), put the checkpoint in the `checkpoints` folder. 
- Specify the checkpoint and corresponding benchmarks in the provided evaluating script and then run it:
```bash
./tools/test.sh
```

### Training
- Specify the benchmarks in the provided training script and then run it:
```bash
./tools/train.sh
```


## 🙌 Acknowledgments

Our work is inspired by [Rein](https://github.com/w1oves/Rein), [Earth-Adapter](https://github.com/VisionXLab/Earth-Adapter), and [CrossEarth](https://github.com/VisionXLab/CrossEarth). We are grateful for their outstanding work and code.


## Citation

If you use CrossEarth-Gate in your research or wish to refer to the baseline results, please use the following BibTeX entry.

```BibTeX
@inproceedings{cao2026crossearth,
  title={CrossEarth-Gate: Fisher-Guided Adaptive Tuning Engine for Efficient Adaptation of Cross-Domain Remote Sensing Semantic Segmentation},
  author={Cao, Shilei and Gong, Ziyang and Lin, Hehai and Liu, Yang and Cheng, Jiashun and Hu, Xiaoxing and Liang, Haoyuan and Li, Guowen and Qin, Chengwei and Cheng, Hong and others},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={13222--13233},
  year={2026}
}
```