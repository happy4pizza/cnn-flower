# flowers_module.py

import torch
from torchvision.datasets import Flowers102
from torchvision import transforms
from torch.utils.data import Subset

# Standard ImageNet normalization
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

ALL_FLOWER_CLASSES = [
    'alpine sea holly', 'anthurium', 'artichoke', 'azalea', 'ball moss', 'balloon flower',
    'barbeton daisy', 'bearded iris', 'bee balm', 'bird of paradise', 'bishop of llandaff',
    'black-eyed susan', 'blackberry lily', 'blanket flower', 'bolero deep blue', 'bougainvillea',
    'bromelia', 'buttercup', 'californian poppy', 'camellia', 'canna lily', 'canterbury bells',
    'cape flower', 'carnation', 'cautleya spicata', 'clematis', "colt's foot", 'columbine',
    'common dandelion', 'corn poppy', 'cyclamen', 'daffodil', 'desert-rose', 'english marigold',
    'fritillary', 'garden phlox', 'gaura', 'gazania', 'geranium', 'giant white arum lily',
    'globe thistle', 'globe-flower', 'grape hyacinth', 'great masterwort', 'hard-leaved pocket orchid',
    'hibiscus', 'hippeastrum', 'iris', 'japanese anemone', 'king protea', 'lenten rose',
    'lotus', 'love in the mist', 'magnolia', 'mallow', 'marigold', 'mexican aster',
    'mexican petunia', 'monkshood', 'moon orchid', 'morning glory', 'orange dahlia',
    'osteospermum', 'oxeye daisy', 'passion flower', 'pelargonium', 'peruvian lily', 'petunia',
    'pincushion flower', 'pink primrose', 'pink-yellow dahlia?', 'poinsettia', 'primula',
    'prince of wales feathers', 'purple coneflower', 'red ginger', 'rose', 'ruby-lipped cattleya',
    'siam tulip', 'snapdragon', 'spear thistle', 'spring crocus', 'stemless gentian', 'sunflower',
    'sweet pea', 'sweet william', 'sword lily', 'thorn apple', 'tiger lily', 'toad lily',
    'tree mallow', 'tree poppy', 'trumpet creeper', 'wallflower', 'water lily', 'watercress',
    'wild pansy', 'windflower', 'yellow iris'
]

def get_target_indices(target_classes):
    return [ALL_FLOWER_CLASSES.index(cls) for cls in target_classes]

def get_class_mapping(target_indices):
    return {idx: new for new, idx in enumerate(target_indices)}

def load_filtered_flowers(split, target_indices, class_mapping):
    dataset = Flowers102(root="./data", split=split, transform=transform, download=True)
    keep = [i for i, lab in enumerate(dataset._labels) if (lab - 1) in target_indices]
    dataset._labels = [class_mapping[lab - 1] for lab in dataset._labels if (lab - 1) in target_indices]
    return Subset(dataset, list(range(len(dataset._labels))))
