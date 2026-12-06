# Toybox 3D rotations: results (prompt v2)

## qwen_qwen3.8-27b_off

40 questions; accuracy 0.300 (chance 0.167); invalid replies 0; cost $0.005

Accuracy by rotation type:

| type                |   correct_bool |
|:--------------------|---------------:|
| picture plane (E/F) |          0.083 |
| tip (C/D)           |          0.286 |
| turntable (A/B)     |          0.5   |

Accuracy by image order: original (Image 1 = start pose) 0.400, swapped (Image 1 = rotated pose) 0.200; by type and order:

| type                |   original |   swapped |
|:--------------------|-----------:|----------:|
| picture plane (E/F) |      0.167 |     0     |
| tip (C/D)           |      0.429 |     0.143 |
| turntable (A/B)     |      0.571 |     0.429 |

Confusion (rows = true, columns = chosen):

| correct   |   A |   B |   C |   D |   E |
|:----------|----:|----:|----:|----:|----:|
| A         |   7 |   0 |   0 |   0 |   0 |
| B         |   7 |   0 |   0 |   0 |   0 |
| C         |   3 |   0 |   2 |   2 |   0 |
| D         |   4 |   0 |   1 |   2 |   0 |
| E         |   3 |   1 |   0 |   1 |   1 |
| F         |   4 |   0 |   0 |   0 |   2 |

Accuracy by toy:

|              |   car_07 |   car_12 |   car_15 |   car_18 |   car_19 |   car_22 |   car_28 |   duck_02 |   duck_05 |   duck_17 |   duck_24 |   giraffe_17 |   giraffe_28 |   horse_10 |   horse_17 |   horse_18 |   truck_02 |   truck_10 |   truck_14 |   truck_23 |
|:-------------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|----------:|----------:|----------:|----------:|-------------:|-------------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|
| correct_bool |        1 |      0.5 |        0 |        0 |        0 |      0.5 |      0.5 |         0 |         0 |         0 |       0.5 |            0 |          0.5 |        0.5 |          0 |        0.5 |        0.5 |        0.5 |          0 |        0.5 |

Swap consistency (answer to the swapped pair is the inverse of the answer to the original): 0.150 over 20 pairs.

Letter scores (top-10 logprobs returned with all six letters for 27 of 40 questions): argmax accuracy 0.259, axis 0.630, direction given the true axis 0.519; after removing each letter's mean score (leave-one-out): accuracy 0.556, axis 0.889, direction 0.593. Chance: 0.167 / 0.333 / 0.5.

Most common errors (true -> chosen): B->A (7); D->A (4); F->A (4)

## qwen_qwen3.8-27b_on

40 questions; accuracy 0.925 (chance 0.167); invalid replies 0; cost $0.354

Accuracy by rotation type:

| type                |   correct_bool |
|:--------------------|---------------:|
| picture plane (E/F) |          1     |
| tip (C/D)           |          0.786 |
| turntable (A/B)     |          1     |

Accuracy by image order: original (Image 1 = start pose) 0.900, swapped (Image 1 = rotated pose) 0.950; by type and order:

| type                |   original |   swapped |
|:--------------------|-----------:|----------:|
| picture plane (E/F) |      1     |     1     |
| tip (C/D)           |      0.714 |     0.857 |
| turntable (A/B)     |      1     |     1     |

Confusion (rows = true, columns = chosen):

| correct   |   A |   B |   C |   D |   E |   F |
|:----------|----:|----:|----:|----:|----:|----:|
| A         |   7 |   0 |   0 |   0 |   0 |   0 |
| B         |   0 |   7 |   0 |   0 |   0 |   0 |
| C         |   0 |   0 |   5 |   1 |   1 |   0 |
| D         |   0 |   0 |   1 |   6 |   0 |   0 |
| E         |   0 |   0 |   0 |   0 |   6 |   0 |
| F         |   0 |   0 |   0 |   0 |   0 |   6 |

Accuracy by toy:

|              |   car_07 |   car_12 |   car_15 |   car_18 |   car_19 |   car_22 |   car_28 |   duck_02 |   duck_05 |   duck_17 |   duck_24 |   giraffe_17 |   giraffe_28 |   horse_10 |   horse_17 |   horse_18 |   truck_02 |   truck_10 |   truck_14 |   truck_23 |
|:-------------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|----------:|----------:|----------:|----------:|-------------:|-------------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|
| correct_bool |        1 |        1 |        1 |        1 |        1 |        1 |        1 |         0 |         1 |       0.5 |         1 |            1 |            1 |          1 |          1 |          1 |          1 |          1 |          1 |          1 |

Swap consistency (answer to the swapped pair is the inverse of the answer to the original): 0.950 over 20 pairs.

Most common errors (true -> chosen): C->D (1); D->C (1); C->E (1)
