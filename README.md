# Decision Boundaries: What a Classifier Has Actually Learned

A classifier does not store the data, it draws a boundary between the classes. In two dimensions
that boundary can be drawn on top of the points, and the picture says more than any accuracy
number: you can see immediately whether it is too simple, about right, or fitting individual
points.

This project trains five classifiers on the same two-moon dataset and draws each boundary on the
same axes.

## The data

`make_moons` from scikit-learn: 400 points in two interleaving crescents, with noise 0.30, split
into 260 training and 140 test points. The two crescents interleave, so no straight line can
separate them, and the noise means some points sit on the wrong side of the true boundary.

## Results

| model | train accuracy | test accuracy | the boundary |
|---|---|---|---|
| Logistic Regression | 0.808 | 0.871 | a straight line; it cannot follow the crescents |
| k-NN, k = 1 | 1.000 | 0.843 | wiggly, memorises single points |
| k-NN, k = 25 | 0.892 | 0.893 | smooth, follows the shape of the data |
| Decision Tree, depth 5 | 0.938 | 0.871 | straight axis-aligned cuts |
| SVM, RBF kernel | 0.896 | 0.900 | smooth curve, best test score |

The k = 1 neighbour model scores a perfect 1.000 on the training data and has the worst test score
of the five. It is not learning the shape of the moons, it is memorising the individual points, and
the noise that sits on each one goes with them. The linear model has the opposite problem: no
amount of training will let one straight line separate two interleaving crescents, so it stops
around 0.87 and no further.

## Figures

### The boundaries

![Decision boundaries of five classifiers](figures/01_decision_boundaries.png)

Same data, same axes, five models. The linear boundary is a single line. The k = 1 boundary wraps
around individual points. The k = 25 and SVM boundaries follow the crescent shape smoothly.

### How k changes the boundary

![k-NN at k = 1, 5, 15 and 45](figures/02_knn_k.png)

One model, four values of k. Small k gives a jagged boundary that chases individual points; large k
gives a smoother boundary that follows the shape of the data and generalises better.

## Files

```
decision_boundary.py   the whole project, one file
requirements.txt       numpy, scikit-learn and matplotlib
figures/               the two figures above
```

## How to run

```
pip install -r requirements.txt
python decision_boundary.py
```

The script prints the table above and writes the figures into `figures/`. The dataset is generated
inside the script with a fixed seed, so the numbers and the pictures reproduce exactly.
