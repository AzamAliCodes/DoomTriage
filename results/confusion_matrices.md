# Confusion matrices (rows = true class, columns = predicted)

### Confusion matrix — baseline — test_crossrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 43 | 68 | 0 | 6 |
| **feature** (true) | 0 | 26 | 0 | 0 |
| **documentation** (true) | 0 | 4 | 2 | 2 |
| **question** (true) | 4 | 23 | 0 | 54 |


### Confusion matrix — baseline — test_inrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 75 | 6 | 3 | 3 |
| **feature** (true) | 2 | 29 | 0 | 1 |
| **documentation** (true) | 6 | 7 | 14 | 1 |
| **question** (true) | 1 | 2 | 0 | 4 |


### Confusion matrix — embedlr — test_crossrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 29 | 51 | 1 | 36 |
| **feature** (true) | 1 | 25 | 0 | 0 |
| **documentation** (true) | 1 | 5 | 0 | 2 |
| **question** (true) | 1 | 19 | 1 | 60 |


### Confusion matrix — embedlr — test_inrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 56 | 6 | 11 | 14 |
| **feature** (true) | 3 | 20 | 0 | 9 |
| **documentation** (true) | 3 | 1 | 17 | 7 |
| **question** (true) | 3 | 0 | 1 | 3 |


### Confusion matrix — finetune — test_crossrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 49 | 50 | 0 | 18 |
| **feature** (true) | 1 | 21 | 0 | 4 |
| **documentation** (true) | 0 | 5 | 1 | 2 |
| **question** (true) | 3 | 5 | 0 | 73 |


### Confusion matrix — finetune — test_inrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 62 | 11 | 7 | 7 |
| **feature** (true) | 1 | 29 | 0 | 2 |
| **documentation** (true) | 1 | 3 | 23 | 1 |
| **question** (true) | 1 | 0 | 0 | 6 |


### Confusion matrix — zeroshot — test_crossrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 14 | 29 | 8 | 66 |
| **feature** (true) | 2 | 6 | 3 | 15 |
| **documentation** (true) | 2 | 0 | 1 | 5 |
| **question** (true) | 5 | 13 | 3 | 28 |


### Confusion matrix — zeroshot — test_inrepo

Rows = true class, columns = predicted class.

| true \ predicted | bug | feature | documentation | question |
|---|---|---|---|---|
| **bug** (true) | 32 | 15 | 4 | 36 |
| **feature** (true) | 3 | 9 | 4 | 16 |
| **documentation** (true) | 2 | 8 | 6 | 12 |
| **question** (true) | 0 | 4 | 1 | 2 |

