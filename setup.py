from setuptools import setup, find_packages

setup(
    name='lighthouse',
    version='0.1',
    install_requires=['easydict', 'pandas', 'tqdm', 'pyyaml', 'scikit-learn', 'ffmpeg-python',
                      'ftfy', 'regex', 'einops', 'gradio', 'torchlibrosa', 'librosa',
                      'msclap', 'transformers<=4.51.3', 'numpy<2,>=1.24', 'clip@git+https://github.com/openai/CLIP.git'],
    # fvcore is only needed for the clip_slowfast* features (SlowFast video
    # encoder); its build chain (fvcore -> iopath) fails under modern
    # Python/setuptools, so it's optional: pip install -e .[slowfast]
    extras_require={'slowfast': ['fvcore']},
    packages=find_packages(exclude=['training']),
)
