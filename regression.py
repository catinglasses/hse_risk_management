import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")


class LoanDataLoader:
    """Asynchronously load and preprocess loan data from CSV."""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.data_frame: Optional[pd.DataFrame] = None

    async def load(self) -> pd.DataFrame:
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor() as pool:
            df = await loop.run_in_executor(pool, pd.read_csv, self.file_path)
        df["Experience"] = df["Experience"].clip(lower=0)
        self.data_frame = df
        return df


class LoanModelTrainer:
    """Train logistic regression models with feature scaling."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.trained_models: Dict[Tuple[str, ...], LogisticRegression] = {}

    def prepare_data(
        self, data_frame: pd.DataFrame, feature_columns: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        features = data_frame[feature_columns].values
        scaled_features = self.scaler.fit_transform(features)
        target = data_frame["Personal Loan"].values
        return scaled_features, target

    def train(
        self, data_frame: pd.DataFrame, feature_columns: List[str],
    ) -> None:
        features, target = self.prepare_data(data_frame, feature_columns)
        model = LogisticRegression()
        model.fit(features, target)
        self.trained_models[tuple(feature_columns)] = model

    def predict(
        self,
        feature_columns: List[str],
        applicant_features: List[Union[int, float]],
    ) -> Tuple[int, float]:
        model = self.trained_models[tuple(feature_columns)]
        transformed_features = self.scaler.transform([applicant_features])
        prediction = model.predict(transformed_features)
        approval_prob = model.predict_proba(transformed_features)[0][1]
        return prediction[0], approval_prob


class LoanVisualization:
    """Generate plots and visualize logistic regression decision boundaries."""

    def __init__(
        self,
        data_frame: pd.DataFrame,
        trainer: LoanModelTrainer,
    ) -> None:
        self.df = data_frame
        self.trainer = trainer

    def _create_meshgrid(
        self, feature_pair: List[str], grid_size: int = 60,
    ) -> Tuple[np.ndarray, np.ndarray]:
        features = self.df[feature_pair]

        if feature_pair[0] == "Education":
            x_min, x_max = 0, 5  # Education levels are typically 1, 2, 3
            x_step = 1
        else:
            x_min = features[feature_pair[0]].min() - 1
            x_max = features[feature_pair[0]].max() + 1
            x_step = (x_max - x_min) / grid_size

        y_min = features[feature_pair[1]].min() - 1
        y_max = features[feature_pair[1]].max() + 10
        y_step = (y_max - y_min) / grid_size

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, x_step),
            np.arange(y_min, y_max, y_step),
        )
        return xx, yy

    def plot(
        self,
        sample_applicants: List[Dict[str, Union[int, float]]],
        feature_pairs: Optional[List[List[str]]] = None,
    ) -> None:
        if feature_pairs is None:
            feature_pairs = [
                ["CCAvg", "Income"],
                ["Age", "Income"],
                ["Education", "Income"],
                ["Experience", "Income"],
            ]

        fig, axes = plt.subplots(2, 2, figsize=(18, 8))

        colors = ["green", "blue", "yellow", "white"]
        markers = ["o", "s", "D", "X"]

        for row_idx in range(2):
            for col_idx in range(2):
                feature_pair = feature_pairs[row_idx * 2 + col_idx]
                self.trainer.train(self.df, feature_pair)
                _, target = self.trainer.prepare_data(self.df, feature_pair)
                model = self.trainer.trained_models[tuple(feature_pair)]
                original_features = self.df[feature_pair]

                xx, yy = self._create_meshgrid(feature_pair)
                grid_points = np.c_[xx.ravel(), yy.ravel()]
                scaled_points = self.trainer.scaler.transform(grid_points)
                proba = model.predict_proba(scaled_points)[:, 1].reshape(xx.shape)

                contour = axes[row_idx, col_idx].contourf(xx, yy, proba, alpha=0.8, cmap="viridis", levels=55)

                scatter = axes[row_idx, col_idx].scatter(
                    original_features[feature_pair[0]],
                    original_features[feature_pair[1]],
                    c=target,
                    edgecolors="k",
                    alpha=0.6,
                    cmap="viridis",
                )

                cbar = plt.colorbar(contour, ax=axes[row_idx, col_idx])
                cbar.set_label("Approval Probability", rotation=270, labelpad=15)

                for i, applicant in enumerate(sample_applicants):
                    val1 = applicant[feature_pair[0]]
                    val2 = applicant[feature_pair[1]]
                    pred, prob = self.trainer.predict(feature_pair, [val1, val2])

                    axes[row_idx, col_idx].scatter(
                        val1,
                        val2,
                        s=100,
                        c=colors[i],
                        edgecolors="black",
                        marker=markers[i],
                        label=f"Applicant {i+1}: {prob:.1%}",
                    )

                    print(f"{feature_pair[0]}-{feature_pair[1]} - Applicant {i+1}:")
                    print(f"  Features: {feature_pair[0]}={val1}, {feature_pair[1]}={val2}")
                    print(f"  Prediction: {'Approved' if pred == 1 else 'Denied'}")
                    print(f"  Probability: {prob:.2%}\n")

                axes[row_idx, col_idx].set_title(f"{feature_pair[0]} vs {feature_pair[1]}")
                axes[row_idx, col_idx].set_xlabel(feature_pair[0])
                axes[row_idx, col_idx].set_ylabel(feature_pair[1])
                axes[row_idx, col_idx].legend(loc="upper left", labelcolor="black", bbox_to_anchor=(-0.45, 1))
                axes[row_idx, col_idx].grid(True, linestyle="--", alpha=0.7)

        plt.subplots_adjust(wspace=0.3, hspace=0.3)
        plt.tight_layout()
        plt.show()


class LoanPredictorApp:
    """Coordinator class for async loan prediction operations and visualization."""

    def __init__(self, data_file_path: str) -> None:
        self.data_loader = LoanDataLoader(data_file_path)
        self.model_trainer = LoanModelTrainer()
        self.visualizer: Optional[LoanVisualization] = None
        self.df: Optional[pd.DataFrame] = None

    async def run(self) -> None:
        self.df = await self.data_loader.load()
        self.visualizer = LoanVisualization(self.df, self.model_trainer)

        sample_applicants = [
            {"CCAvg": 1.5, "Age": 35, "Education": 2, "Income": 50, "Experience": 20},
            {"CCAvg": 4.0, "Age": 45, "Education": 3, "Income": 120, "Experience": 35},
            {"CCAvg": 0.5, "Age": 25, "Education": 1, "Income": 25, "Experience": 5},
            {"CCAvg": 5.0, "Age": 65, "Education": 3, "Income": 50, "Experience": 42},
        ]

        self.visualizer.plot(sample_applicants)


if __name__ == "__main__":
    app = LoanPredictorApp("Bank_Personal_Loan_Modelling.csv")
    asyncio.run(app.run())
