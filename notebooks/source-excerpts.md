# Selected original cells

**Source-based adaptation.** Derived from [breast_cancer_classification.ipynb](https://github.com/Rinarinna/codes/blob/67ccd0b6ed0e8fe78fd72b03b7b93121fe882c50/breast_cancer_classification.ipynb). The local notebook matched the GitHub blob. All results below come from a fresh run of this refactor.

Source notebook SHA-256 `9b0580c3ae8ff1c484f0adf45a67125e9a5dd1fd392fdaf77bddf879c9a95b9c`.

Historical excerpts for comparison. These depend on the original notebook context. Use analysis.ipynb for the executable workflow.

## Cell 4 (zero-based)

```python
# Load data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')
```

## Cell 48 (zero-based)

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape, sep='\n')
```

## Cell 55 (zero-based)

```python
# 2.3 Преобразование данных
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

## Cell 64 (zero-based)

```python
model = LogisticRegression(random_state=SEED)
model.fit(X_train_scaled, y_train)
```

## Cell 84 (zero-based)

```python
rf_model = RandomForestClassifier(random_state=SEED)
rf_model.fit(X_train_scaled, y_train)


y_pred_rf = rf_model.predict(X_test_scaled)
y_pred_rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

print("\nМатрица ошибок для RandomForestClassifier:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nОтчет по классификации для RandomForestClassifier:")
print(classification_report(y_test, y_pred_rf))

print("\nAUC Score для RandomForestClassifier:", roc_auc_score(y_test, y_pred_rf_proba))
```
