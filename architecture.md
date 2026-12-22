# UML Activity Diagram — Telecom Churn Prediction

```mermaid
flowchart TD
    A([Start training]) --> B[Download and load UCI dataset]
    B --> C[Select 13 features and Churn target]
    C --> D[Stratified 80/20 train-test split]
    D --> E[Fit median imputer on training features]
    E --> F[Train Random Forest classifier]
    D --> G[Train most-frequent baseline]
    F --> H[Evaluate both on same held-out test set]
    G --> H
    H --> I[Save fitted preprocessing and model pipeline]
    I --> J([Training complete])

    K([Visitor opens public web app]) --> L[Enter 13 feature values]
    L --> M{Values valid?}
    M -- No --> N[Show validation feedback]
    N --> L
    M -- Yes --> O[Load saved fitted pipeline]
    I -. shared fitted pipeline .-> O
    O --> P[Predict churn class and probability]
    P --> Q[Display result]
    Q --> R([End])
```

The training and prediction workflows share the exact same fitted scikit-learn pipeline, including its fitted median imputer and Random Forest classifier.
