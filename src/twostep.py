import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from src.modelclass import ModelClass

class TwoStep:
    def __init__(
            self,
            binary_model: BaseEstimator,
            multiclass_model: BaseEstimator,
            X: pd.DataFrame | any,
            y: pd.DataFrame | any,
            classtoisolate: str,
            random_state: int | np.random.RandomState | None = 42,
            test_size: float | int | None = 0.2
    ):

        self.binary_model = binary_model
        self.multiclass_model = multiclass_model
        self.X = X
        self.y = y
        self.classtoisolate = classtoisolate
        self.random_state = random_state
        self.test_size = test_size

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=self.test_size, random_state=self.random_state, stratify=self.y, shuffle=True
        )

        self.y_binary = np.where(self.y_train == self.classtoisolate, 1, 0)
        self.y_test_binary = np.where(self.y_test == self.classtoisolate, 1, 0)
        self.stage1_model = ModelClass.with_splits(
            model=self.binary_model,
            X_train=self.X_train,
            y_train=self.y_binary,
            X_test=self.X_test,
            y_test=self.y_test_binary,
            random_state=self.random_state
        )

        self.X_train_stage2 = self.X_train[self.y_binary == 0]
        self.y_train_stage2 = self.y_train[self.y_binary == 0]

        self.X_test_stage2 = self.X_test[self.y_test_binary == 0]
        self.y_test_stage2 = self.y_test[self.y_test_binary == 0]

        self.stage2_model = ModelClass.with_splits(
            model=self.multiclass_model,
            X_train=self.X_train_stage2,
            y_train=self.y_train_stage2,
            X_test=self.X_test_stage2,
            y_test = self.y_test_stage2,
            random_state= self.random_state
        )

    def hyperparameters_tuning(
        self,
        param_distributions1: map,
        param_distributions2: map,
        scoring1: str | None = "f1_macro",
        scoring2: str | None = "f1_macro"
    ):
        self.param_distributions1 = param_distributions1
        self.param_distributions2 = param_distributions2
        self.stage1_best_model,_,_ = self.stage1_model.hyperparameter_tuning(param_distributions=param_distributions1, scoring = scoring1, verbose=2)
        self.stage2_best_model,_,_ = self.stage2_model.hyperparameter_tuning(param_distributions=param_distributions2, scoring = scoring2, verbose = 2)

    def predict(self):
        y_pred = self.stage1_best_model.predict(self.X_test)

        final_preds = np.full(
            shape=len(y_pred),
            fill_value=self.classtoisolate,
            dtype=object,
        )

        # 3. Trova gli indici dove lo Stadio 1 ha detto "0" (Attacco)
        attack_mask = (y_pred == 0)

        # 4. Passa SOLO quelle righe allo Stadio 2 e salva le sue predizioni
        if np.any(attack_mask):
            final_preds[attack_mask] = self.stage2_best_model.predict(self.X_test[attack_mask])

        print(classification_report(self.y_test,final_preds))
    
        
