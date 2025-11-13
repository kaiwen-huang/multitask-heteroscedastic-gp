import numpy as np
import pandas as pd
import forestci as fci

from econml.grf import CausalForest as CF
from sklearn.ensemble import RandomForestRegressor

from src.data.synthetic import TreatY
from src.models import TreatmentEffectModel


class RandomForest(TreatmentEffectModel):
    def __init__(self):
        pass

    def fit(self, X_train, Y_train):
        self.X_train = X_train
        self.Y_train = Y_train

        np_X_train_z0 = X_train.df.loc[Y_train.df["z"] == 0].values
        np_Y_train_z0 = Y_train.df.loc[Y_train.df["z"] == 0, "y"].values
        np_X_train_z1 = X_train.df.loc[Y_train.df["z"] == 1].values
        np_Y_train_z1 = Y_train.df.loc[Y_train.df["z"] == 1, "y"].values

        self.forest_z0 = RandomForestRegressor(n_estimators=2000, random_state=42)
        self.forest_z0.fit(np_X_train_z0, np_Y_train_z0)
        self.forest_z1 = RandomForestRegressor(n_estimators=2000, random_state=42)
        self.forest_z1.fit(np_X_train_z1, np_Y_train_z1)

        # for forestci
        self.np_X_train_z0 = np_X_train_z0
        self.np_X_train_z1 = np_X_train_z1

    def predict(self, np_X_test) -> TreatY:
        Y = pd.DataFrame()
        Y["y0"] = self.forest_z0.predict(np_X_test)
        Y["sig0"] = np.sqrt(fci.random_forest_error(self.forest_z0, self.np_X_train_z0, np_X_test))
        Y["y1"] = self.forest_z1.predict(np_X_test)
        Y["sig1"] = np.sqrt(fci.random_forest_error(self.forest_z1, self.np_X_train_z1, np_X_test))
        Y["eff_mu"] = Y["y1"] - Y["y0"]
        Y["eff_sig"] = np.sqrt(Y["sig1"] ** 2 + Y["sig0"] ** 2)

        return TreatY(Y)

    def to_record(self):
        return {}


class CausalForest(TreatmentEffectModel):
    def __init__(self):
        pass

    def fit(self, X_train, Y_train):
        np_X_train = X_train.df.values
        np_Y_train = Y_train.df["y"].values
        np_Z_train = Y_train.df["z"].values

        self.forest = CF()
        self.forest.fit(X=np_X_train, T=np_Z_train, y=np_Y_train)

    def predict(self, np_X_test) -> TreatY:
        result = self.forest.predict_and_var(np_X_test)

        Y = pd.DataFrame()
        Y["eff_mu"] = result[0].reshape(len(np_X_test))
        Y["eff_sig"] = np.sqrt(result[1].reshape(len(np_X_test)))

        return TreatY(Y)

    def to_record(self):
        return {}
