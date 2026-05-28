from abc import ABC, abstractmethod
import lightning as pl
from torch.utils.data import Dataset, DataLoader


class AbstractDataset(ABC, Dataset):

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, idx):
        pass

    @property
    @abstractmethod
    def x(self):
        pass

    @property
    @abstractmethod
    def y(self):
        pass


class AbstractData(ABC):

    @property
    @abstractmethod
    def train_data(self) -> AbstractDataset:
        pass

    @property
    @abstractmethod
    def test_data(self) -> AbstractDataset:
        pass




class AbstractLightningDataModule(pl.LightningDataModule, AbstractData, ABC):
    """
    A base class that unifies AbstractData with PyTorch Lightning's DataModule.
    """

    @property
    @abstractmethod
    def train_data(self) -> AbstractDataset:
        pass

    @property
    def val_data(self) -> AbstractDataset:
        """Optional: if we want a separate validation dataset"""
        return None

    @property
    @abstractmethod
    def test_data(self) -> AbstractDataset:
        pass

    def train_dataloader(self):
        # default to a batch_size or let the subclass define it
        return DataLoader(self.train_data, batch_size=32, shuffle=True)

    def val_dataloader(self):
        if self.val_data is not None:
            return DataLoader(self.val_data, batch_size=32, shuffle=False)
        return None

    def test_dataloader(self):
        return DataLoader(self.test_data, batch_size=len(self.test_data), shuffle=False)
