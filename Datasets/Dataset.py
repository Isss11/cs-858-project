from datasets import load_dataset

valid_splits = {"train", "test", "validation"}

"""
Loads datasets programmatically without needing to download the entire dataset.
"""
class Dataset:
    def __init__(self, name):
        self.name = name
        self.data = self.load(self.name)
        
    # Loads full dataset
    def load(self, streaming=True):
        return load_dataset(self.name, streaming=streaming)
    
    # Loads image at specified index into the dataset
    def load_image(self, split, i):        
        Dataset.valid_split(split)
        
        image_iterator = iter(self.data[split])
        image = None
        
        for i in range(i + 1):
            image = next(image_iterator)
        
        return image
    
    # Loads images between the left and right pointers (inclusive)
    def load_images_by_range(self, split, l, r):
        images = []
        
        for i in range(l, r + 1):
            images.append(self.load_image(split, i))
            
        return images

    def get_label_name(self, split, image):
        Dataset.valid_split(split)
        
        return self.data[split].int2str(image["label"])
    
    @staticmethod
    def valid_split(split):
        if split not in valid_splits:
            raise ValueError(f"'{split}' is not a valid dataset split.")