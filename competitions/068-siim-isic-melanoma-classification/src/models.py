"""画像モデルと、学習 fold 内で適合するメタデータ前処理。"""

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import Tensor, nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

NUMERIC = ["age_approx"]
CATEGORICAL = ["sex", "anatom_site_general_challenge"]


def metadata_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "age",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                NUMERIC,
            ),
            (
                "categories",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="missing"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                CATEGORICAL,
            ),
        ]
    )


def metadata_model(
    train: pd.DataFrame, labels: np.ndarray
) -> tuple[ColumnTransformer, LogisticRegression]:
    transform = metadata_preprocessor()
    features = transform.fit_transform(train)
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(features, labels)
    return transform, classifier


class ImageClassifier(nn.Module):
    def __init__(self, metadata_width: int, *, pretrained: bool) -> None:
        super().__init__()
        self.encoder = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        classifier = self.encoder.classifier[1]
        if not isinstance(classifier, nn.Linear):
            raise TypeError("Unexpected EfficientNet classifier")
        self.encoder.classifier = nn.Sequential()
        self.dropout = nn.Dropout(p=0.2)
        self.head = nn.Linear(classifier.in_features + metadata_width, 1)

    def forward(self, image: Tensor, metadata: Tensor) -> Tensor:
        encoded = self.encoder(image)
        return self.head(self.dropout(torch.cat((encoded, metadata), dim=1))).squeeze(1)
