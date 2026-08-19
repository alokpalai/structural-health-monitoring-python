import numpy as np
import pandas as pd

from shm.detection import BaselineModel

COLUMNS = ["f1", "f2", "f3"]


def test_baseline_scores_its_own_data_low_and_an_outlier_high():
    rng = np.random.default_rng(0)
    train = pd.DataFrame(rng.standard_normal((200, 3)), columns=COLUMNS)
    model = BaselineModel(COLUMNS).fit(train)

    assert model.distance(train).mean() < 5          # expected value is p = 3

    outlier = pd.DataFrame([[8.0, 8.0, 8.0]], columns=COLUMNS)
    assert model.distance(outlier)[0] > model.threshold()


def test_threshold_loosens_when_the_baseline_is_small():
    """Fewer baseline records means more uncertainty, so a looser limit."""
    rng = np.random.default_rng(1)
    big = pd.DataFrame(rng.standard_normal((500, 3)), columns=COLUMNS)

    assert (BaselineModel(COLUMNS).fit(big.iloc[:15]).threshold()
            > BaselineModel(COLUMNS).fit(big).threshold())