class DatasetRegistry:
    registry = {}

    @classmethod
    def register(cls, name=None):
        def decorator(dataset):
            cls.registry[name or dataset.__name__.lower()] = dataset
            return dataset

        return decorator

    @classmethod
    def get_dataset(cls, name):
        try:
            return cls.registry[name]
        except KeyError as exc:
            raise ValueError(f"The name {name} is not in the dataset registry") from exc
