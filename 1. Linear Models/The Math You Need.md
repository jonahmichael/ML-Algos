# Prerequisites - The Math You Need

We'll cover exactly what's needed for Linear Regression and the linear models family. Nothing extra.

---

### 1. Variables & Functions

You already know this intuitively. A **function** maps an input to an output.

```
y = f(x)
```

In ML, `x` is your input (feature), `y` is what you're trying to predict. That's it.

When you have multiple inputs:

```
y = f(x₁, x₂, x₃, ..., xₙ)
```

---

### 2. The Equation of a Line

```
y = mx + c
```

- `m` → slope (how steep the line is)
- `c` → intercept (where it crosses the y-axis)

**What does slope mean intuitively?**

If `m = 2`, then every time `x` increases by 1, `y` increases by 2. That's the *rate of change*.

In ML we write the same thing as:

```
y = w·x + b
```

- `w` → weight (same as slope)
- `b` → bias (same as intercept)

You'll see `w` and `b` *everywhere*.

---

### 3. Summation Notation

```
Σᵢ xᵢ  means  x₁ + x₂ + x₃ + ... + xₙ
```

When you see `(1/n) Σ xᵢ` - that's just the **mean** of x.

---

### 4. What is a Derivative?

A derivative measures **how fast something changes**.

```
If y = x²,  then  dy/dx = 2x
```

That means: at any point `x`, the slope of the curve is `2x`.

**Why do we care?** Because in ML, we want to minimize error. A derivative tells us *which direction to move* to reduce that error.

Three rules you need to remember:

| Function | Derivative |
|----------|-----------|
| `y = c` (constant) | `0` |
| `y = xⁿ` | `n·xⁿ⁻¹` |
| `y = ax + b` | `a` |

That's genuinely all you need for now.

---

### 5. What is a Matrix? (lightweight intro)

A **vector** is a column of numbers:

```
x = [2, 5, 3]   ← one data point with 3 features
```

A **matrix** is multiple rows of vectors:

```
X = [[2, 5, 3],
     [1, 4, 6],
     [7, 2, 1]]   ← 3 data points, each with 3 features
```

**Dot product** - you'll use this constantly:

```
[a, b] · [c, d]  =  a·c + b·d
```

It's just multiply-then-sum, element by element.

---

### 6. What is Error / Loss?

Given a prediction `ŷ` and the actual value `y`, the error is:

```
error = y - ŷ
```

But errors can be negative (if you overshot), so we square them:

```
squared error = (y - ŷ)²
```

Average this over all your data points → **Mean Squared Error (MSE)**:

```
MSE = (1/n) Σ (yᵢ - ŷᵢ)²
```

This is the number Linear Regression is trying to *minimize*. Everything flows from this.

---
