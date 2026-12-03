<br />
<div align="center">
  <a href="https://github.com/MarioSieg/magnetron">
    <img src="https://raw.githubusercontent.com/MarioSieg/magnetron/develop/media/logo.png" alt="Magnetron Logo" width="200" height="200">
  </a>
<h3 align="center">magnetron cheatsheet</h3>
  <p align="center">
    Reference for data types, operators, and tensor semantics in Magnetron.
  </p>
</div>


# Data Types

Magnetron currently supports the following data types, with additional formats planned (e.g. MXFP8).<br>

|           DType | Type               | Size (bits) | Min value         | Max value        |
|----------------:|--------------------|------------:|-------------------|------------------|
|     `DType.f16` | Floating point     |          16 | $\approx -6.5e4$  | $\approx 6.5e4$  |
|    `DType.bf16` | Floating point     |          16 | $\approx -3.4e38$ | $\approx 3.4e38$ |
|     `DType.f32` | Floating point     |          32 | $\approx -3.4e38$ | $\approx 3.4e38$ |
|    `DType.bool` | Boolean            |           8 | $0$               | $1$              |
|      `DType.i8` | Integer (signed)   |           8 | $-2^{7}$          | $2^{7}-1$        |
|      `DType.u8` | Integer (unsigned) |           8 | $0$               | $2^{8}-1$        |
|     `DType.i16` | Integer (signed)   |          16 | $-2^{15}$         | $2^{15}-1$       |
|     `DType.u16` | Integer (unsigned) |          16 | $0$               | $2^{16}-1$       |
|     `DType.i32` | Integer (signed)   |          32 | $-2^{31}$         | $2^{31}-1$       |
|     `DType.u32` | Integer (unsigned) |          32 | $0$               | $2^{32}-1$       |
|     `DType.i64` | Integer (signed)   |          64 | $-2^{63}$         | $2^{63}-1$       |

### Examples

Create a `float16` tensor filled with zeros:
```python
Tensor.zeros(10, dtype=DType.f16)
```

Create a 2×3 `float32` tensor filled with ones:
```python
Tensor.ones(2, 3, dtype=DType.f32)
```

Create a range tensor of integers from 0 to 9:
```python
Tensor.arange(0, 10, dtype=DType.i64)
```

# Operators

All operations in Magnetron are exposed as **methods on `Tensor`**.
If you are familiar with PyTorch, think `x.sin()` instead of `torch.sin(x)`.

---

## Tensor Creation & Initialization

| Method                         | Description                                                               | Math                          | Example                                          |
|--------------------------------|---------------------------------------------------------------------------|-------------------------------|--------------------------------------------------|
| `Tensor.empty(shape)`          | Create an uninitialized tensor (contents undefined)                       | N/A                           | `x = Tensor.empty(2, 3)`                         |
| `Tensor.empty_like(x)`         | Create an uninitialized tensor with same shape and dtype as input         | N/A                           | `x = Tensor.empty_like(x)`                       |
| `Tensor.full(shape, v)`        | Create tensor filled with constant value                                  | $x_i = v$                     | `x = Tensor.full(2, 3, fill_value=3.0)`          |
| `Tensor.full_like(x, v)`       | Create constant-filled tensor with the same shape as input                | $x_i = v$                     | `x = Tensor.full_like(x, fill_value=3.0)`        |
| `Tensor.zeros(shape)`          | Create tensor filled with zeros                                           | $x_i = 0$                     | `x = Tensor.zeros(2, 3)`                         |
| `Tensor.zeros_like(x)`         | Create tensor filled with zeros and same shape as input                   | $x_i = 0$                     | `x = Tensor.zeros_like(x)`                       |
| `Tensor.ones(shape)`           | Create tensor filled with ones                                            | $x_i = 1$                     | `x = Tensor.ones(2, 3)`                          |
| `Tensor.ones_like(x)`          | Create tensor filled with ones and same shape as input                    | $x_i = 1$                     | `x = Tensor.ones_like(x)`                        |
| `Tensor.uniform(a,b)`          | Fill with uniform random values                                           | $x\sim U(a,b)$                | `x = Tensor.uniform(2, 3, low=-1.0, high=1.0)`   |
| `Tensor.uniform_like(x, a, b)` | Create tensor filled with uniform random values and same shape as input   | $x\sim U(a,b)$                | `x = Tensor.uniform_like(x, low=-1.0, high=1.0)` |
| `Tensor.normal(μ, σ)`          | Fill with normal distribution                                             | $x\sim\mathcal N(\mu,\sigma)$ | `x = Tensor.normal(2, 3, mean=0.0, std=1.0)`     |
| `Tensor.normal_like(x, μ, σ)`  | Create tensor filled with normal random values and same shape as input    | $x\sim\mathcal N(\mu,\sigma)$ | `x = Tensor.normal_like(x, mean=0.0, std=1.0)`   |
| `Tensor.bernoulli(p)`          | Fill with Bernoulli samples                                               | $x\sim\text{Bern}(p)$         | `x = Tensor.bernoulli(2, 3, p=0.5)`              |
| `Tensor.bernoulli_like(x, p)`  | Create tensor filled with bernoulli random values and same shape as input | $x\sim\text{Bern}(p)$         | `x = Tensor.bernoulli_like(x, p=0.5)`            |
| `Tensor.arange(a,b,s)`         | Create evenly spaced values from start to stop                            | $a, a+s, \dots < b$           | `x = Tensor.arange(0, 10, 2)`                    |
| `Tensor.linspace(a,b,n)`       | Create `n` evenly spaced values from start to end inclusive               | $a,\dots,b$                   | `x = Tensor.linspace(0, 1, steps=5)`             |
| `Tensor.meshgrid(xs)`          | Create coordinate grids from 1D tensors                                   | N/A                           | `gx, gy = Tensor.meshgrid([x, y])`               |
| `Tensor.rand_perm(n)`          | Random permutation of integers                                            | permutation of $\{0..n-1\}$   | `x = Tensor.rand_perm(10)`                       |
| `Tensor.one_hot(c)`            | Convert indices to one-hot vectors                                        | $y_{i,j}=[x_i=j]$             | `x = idx.one_hot(10)`                            |
| `Tensor.eye(n,m=None)`         | Create identity matrix                                                    | $I_{ij}=[i=j]$                | `x = Tensor.eye(4)`                              |
| `Tensor.load_image(p)`         | Load image file into tensor                                               | N/A                           | `img = Tensor.load_image("img.png")`             |


## Type & Device Conversion

| Method             | Description                  | Example                 |
|--------------------|------------------------------|-------------------------|
| `cast(dtype)`      | Return tensor with new dtype | `x.cast(DType.f16)` |
| `transfer(device)` | Move tensor to device        | `x.transfer('cuda')`    |

---

## Filling & Mutation

| Method                   | Description                              | Math                                                | Example                         |
|--------------------------|------------------------------------------|-----------------------------------------------------|---------------------------------|
| `fill_(v)`               | Fill tensor in-place with constant value | $x_i=v$                                             | `x.fill_(0)`                    |
| `zeros_()`               | In-place fill with zeros                 | $x_i=0$                                             | `x.zeros_()`                    |
| `ones_()`                | In-place fill with ones                  | $x_i=1$                                             | `x.ones_()`                     |
| `copy_(y)`               | Copy data from another tensor            | $x=y$                                               | `x.copy_(y)`                    |
| `masked_fill(mask,v)`    | Replace values where mask is true        | $x_i=v$ if $m_i$                                    | `y = x.masked_fill(m,0)`        |
| `masked_fill_(mask,v)`   | In-place masked fill                     | N/A                                                 | `x.masked_fill_(m,0)`           |
| `uniform_(a,b)`          | Fill with uniform random values          | $x\sim U(a,b)$                                      | `x.uniform_(0,1)`               |
| `normal_(μ,σ)`           | Fill with normal distribution            | $x\sim\mathcal N(\mu,\sigma)$                       | `x.normal_(0,1)`                |
| `bernoulli_(p)`          | Fill with Bernoulli samples              | $x\sim\text{Bern}(p)$                               | `x.bernoulli_(0.5)`             |
| `Tensor.where(cond,x,y)` | Conditional elementwise selection        | $z_i = x_i \text{ if } c_i \text{ else } y_i$       | `z = Tensor.where(x > 0, x, 0)` |
| `clamp(min,max)`         | Clamp values into an interval            | $y_i=\min(\max(x_i,\mathrm{min}_i),\mathrm{max}_i)$ | `y = x.clamp(-1, 1)`            |

---

## Shape, Views & Indexing

| Method                                    | Description                                                                                                                 | Math                                       | Example                         |
|-------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------|--------------------------------------------|---------------------------------|
| `clone()`                                 | Create a deep copy of the tensor                                                                                            | N/A                                        | `y = x.clone()`                 |
| `copy_(src)`                              | Copy data from src into this tensor in-place                                                                                | $self \leftarrow src$                      | `x.copy_(y)`                    |
| `view(shape)`                             | Create a view with new shape                                                                                                | N/A                                        | `x.view(2, -1)`                 |
| `view_slice(d,s,l)`                       | Slice tensor without copying                                                                                                | $x[s:s+l]$                                 | `x.view_slice(0,0,4)`           |
| `reshape(shape)`                          | Reshape tensor (may copy)                                                                                                   | N/A                                        | `x.reshape(4,3)`                |
| `broadcast(shape)`                        | Broadcast tensor to a target shape as a view when possible                                                                  | N/A                                        | `x.broadcast(2, 3, 4)`          |
| `expand(shape)`                           | Expand singleton dimensions as a zero-stride view                                                                           | N/A                                        | `x.expand(2, 3, 4)`             |
| `transpose(a,b)`                          | Swap two dimensions                                                                                                         | $x^T$                                      | `x.transpose(0,1)`              |
| `permute(dims)`                           | Reorder dimensions arbitrarily                                                                                              | N/A                                        | `x.permute(1,0,2)`              |
| `contiguous()`                            | Ensure tensor is contiguous in memory                                                                                       | N/A                                        | `x = x.contiguous()`            |
| `squeeze()`                               | Remove dimensions of size 1                                                                                                 | N/A                                        | `x.squeeze()`                   |
| `unsqueeze(d)`                            | Insert new dimension                                                                                                        | N/A                                        | `x.unsqueeze(0)`                |
| `flatten(a,b)`                            | Flatten a range of dimensions                                                                                               | N/A                                        | `x.flatten(1)`                  |
| `unflatten(s)`                            | Expand flattened dimension                                                                                                  | N/A                                        | `x.unflatten((2,3))`            |
| `narrow(d,s,l)`                           | Take slice along dimension                                                                                                  | N/A                                        | `x.narrow(1,0,4)`               |
| `movedim(a,b)`                            | Move dimension to new position                                                                                              | N/A                                        | `x.movedim(0,-1)`               |
| `select(d,i)`                             | Select single index along dim                                                                                               | $x[...,i]$                                 | `x.select(1,2)`                 |
| `split(n,d)`                              | Split tensor into chunks                                                                                                    | N/A                                        | `x.split(4,1)`                  |
| `unbind(d)`                               | Remove dim, return tuple of views                                                                                           | N/A                                        | `x.unbind(0)`                   |
| `cat(xs,d)`                               | Concatenate tensors                                                                                                         | N/A                                        | `Tensor.cat([a,b],1)`           |
| `stack(xs,d)`                             | Stack tensors along a new dimension                                                                                         | N/A                                        | `Tensor.stack([a,b],0)`         |
| `hstack(xs)`                              | Stack tensors horizontally                                                                                                  | N/A                                        | `Tensor.hstack([a,b])`          |
| `vstack(xs)`                              | Stack tensors vertically                                                                                                    | N/A                                        | `Tensor.vstack([a,b])`          |
| `dstack(xs)`                              | Stack tensors depthwise                                                                                                     | N/A                                        | `Tensor.dstack([a,b])`          |
| `gather(d,idx)`                           | Gather elements by index tensor                                                                                             | $y_i=x_{idx_i}$                            | `x.gather(1,idx)`               |
| `index_add_(dim, index, source, alpha=1)` | Accumulate scaled source into self at indices along dim                                                                     | $self[i]+=\alpha\cdot source$              | `x.index_add_(0, idx, src)`     |
| `pad(pad, mode="constant", value=0)`      | Pad tensor along dimensions                                                                                                 | N/A                                        | `x.pad((1,1,2,2))`              |
| `repeat(*repeats)`                        | Tile tensor along each dimension                                                                                            | $\mathrm{out}_d = \mathrm{in}_d \cdot r_d$ | `x.repeat(2, 3)`                |
| `repeat_interleave(repeats, dim=None)`    | Repeat each element interleaved along a dimension (or flattened if `dim=None`); `repeats` is int, list, or 1-D int64 tensor | N/A                                        | `x.repeat_interleave(2, dim=0)` |

---

## Reductions

| Method                                            | Description                                                        | Math                                                                          | Example                       |
|---------------------------------------------------|--------------------------------------------------------------------|-------------------------------------------------------------------------------|-------------------------------|
| `mean(dim=-1)`                                    | Compute mean over elements                                         | $\frac1N\sum x$                                                               | `x.mean()`                    |
| `sum(dim=-1)`                                     | Sum elements                                                       | $\sum x$                                                                      | `x.sum()`                     |
| `prod(dim=-1)`                                    | Product of elements                                                | $\prod x$                                                                     | `x.prod()`                    |
| `cusum(dim)`                                      | Cumulative sum along a dimension                                   | $y_i=\sum_{j\le i} x_j$                                                       | `y = x.cusum(0)`              |
| `cuprod(dim)`                                     | Cumulative product along a dimension                               | $y_i=\prod_{j\le i} x_j$                                                      | `y = x.cuprod(0)`             |
| `cumax(dim)`                                      | Cumulative maximum along a dimension                               | $y_i=\max_{j\le i} x_j$                                                       | `values, idx = x.cumax(0)`    |
| `cumin(dim)`                                      | Cumulative minimum along a dimension                               | $y_i=\min_{j\le i} x_j$                                                       | `values, idx = x.cumin(0)`    |
| `min(dim=None, keepdim=False)`                    | Reduction minimum, or elementwise min if argument is tensor/scalar | $\min(x)$ / $\min(x,y)$                                                       | `x.min()` / `x.min(y)`        |
| `max(dim=None, keepdim=False)`                    | Reduction maximum, or elementwise max if argument is tensor/scalar | $\max(x)$ / $\max(x,y)$                                                       | `x.max()` / `x.max(y)`        |                                                                | `x.max()`                     |
| `argmin(dim=-1)`                                  | Index of minimum                                                   | $\arg\min(x)$                                                                 | `x.argmin()`                  |
| `argmax(dim=-1)`                                  | Index of maximum                                                   | $\arg\max(x)$                                                                 | `x.argmax()`                  |
| `any(dim=-1)`                                     | True if any element is non-zero                                    | $\exists x_i\neq0$                                                            | `x.any()`                     |
| `all(dim=-1)`                                     | True if all elements are non-zero                                  | $\forall x_i\neq0$                                                            | `x.all()`                     |
| `topk(k, dim=-1, largest=True, sorted=True)`      | Select k largest values                                            | $ \mathrm{topk}(x,k)=\{(x_{i_j},i_j)\}_{j=1}^k,\;x_{i_1}\ge\dots\ge x_{i_k} $ | `values, indices = x.topk(k)` |
| `sort(dim=-1, descending=False, stable=False)`    | Sort values along a dimension                                      | $ x_{i_1}\le x_{i_2}\le\dots\le x_{i_n} $                                     | `values, indices = x.sort()`  |
| `argsort(dim=-1, descending=False, stable=False)` | Indices that sort along a dimension                                | $ \mathrm{argsort}(x)=(i_1,\dots,i_n) $                                       | `indices = x.argsort()`       |
| `bincount(weights=None, minlength=0)`             | Count occurrences of each non-negative integer in a 1D tensor      | $ y_b=\sum_{i:\,x_i=b} w_i $                                                  | `counts = x.bincount()`       |
| `nonzero()`                                       | Row-major multi-indices of all non-zero elements, shape (N, rank)  | $ \{\,i : x_i \neq 0\,\} $                                                    | `idx = x.nonzero()`           |

---

## Convolution & Resampling

Inputs are batched: `[N, C, L]`, `[N, C, H, W]` or `[N, C, D, H, W]`. Weight is `[C_out, C_in/groups, *K]` for `convXD` and `[C_in, C_out/groups, *K]` for `convTXD`. Also available as layers `nn.Conv1D`, `nn.Conv2D`, `nn.Conv3D`, `nn.ConvT1D`, `nn.ConvT2D`, `nn.ConvT3D`, `nn.Upsample` and `nn.GroupNorm`.

| Method                                                                                            | Description                                                                                                                                                                    | Math                                                                    | Example                                              |
|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|------------------------------------------------------|
| `conv1D(weight, bias=None, stride=1, padding=0, dilation=1, groups=1)`                            | 1D convolution                                                                                                                                                                 | $y_{n,o,l}=b_o+\sum_{c,k} w_{o,c,k}\,x_{n,c,\,ls-p+kd}$                 | `y = x.conv1D(w, b, stride=2)`                       |
| `conv2D(weight, bias=None, stride=1, padding=0, dilation=1, groups=1)`                            | 2D convolution                                                                                                                                                                 | $y_{n,o,i,j}=b_o+\sum_{c,k,l} w_{o,c,k,l}\,x_{n,c,\,is-p+kd,\,js-p+ld}$ | `y = x.conv2D(w, padding=1)`                         |
| `conv3D(weight, bias=None, stride=1, padding=0, dilation=1, groups=1)`                            | 3D convolution                                                                                                                                                                 | as above over three spatial dims                                        | `y = x.conv3D(w)`                                    |
| `convT1D(weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)`         | Transposed 1D convolution                                                                                                                                                      | $y_{n,o,\,is-p+kd}\mathrel{+}=w_{c,o,k}\,x_{n,c,i}$                     | `y = x.convT1D(w, stride=2)`                         |
| `convT2D(weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)`         | Transposed 2D convolution                                                                                                                                                      | as above over two spatial dims                                          | `y = x.convT2D(w, output_padding=1)`                 |
| `convT3D(weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)`         | Transposed 3D convolution                                                                                                                                                      | as above over three spatial dims                                        | `y = x.convT3D(w)`                                   |
| `interpolate(size=None, scale_factor=None, mode='nearest', align_corners=False, antialias=False)` | Resample the spatial dims. Modes: `nearest`, `nearest-exact`, `linear` (3D), `bilinear`/`bicubic` (4D), `trilinear` (5D), `area`. `antialias` applies to bilinear and bicubic. | $y_{n,c,j}=\sum_i w_{j,i}\,x_{n,c,i}$                                   | `y = x.interpolate(scale_factor=2, mode='bilinear')` |

---

## Unary Math Operations

| Method           | Description                  | Math (per element)                      | Example                |
|------------------|------------------------------|-----------------------------------------|------------------------|
| `abs()`          | Absolute value               | $y = \vert x \vert$                     | `y = x.abs()`          |
| `sgn()`          | Sign of each element         | $y = \mathrm{sign}(x)$                  | `y = x.sgn()`          |
| `neg()`          | Negation                     | $y = -x$                                | `y = x.neg()`          |
| `sqr()`          | Square                       | $y = x^2$                               | `y = x.sqr()`          |
| `rcp()`          | Reciprocal                   | $y = \frac{1}{x}$                       | `y = x.rcp()`          |
| `sqrt()`         | Square root                  | $y = \sqrt{x}$                          | `y = x.sqrt()`         |
| `rsqrt()`        | Inverse square root          | $y = \frac{1}{\sqrt{x}}$                | `y = x.rsqrt()`        |
| `log()`          | Natural logarithm            | $y = \ln(x)$                            | `y = x.log()`          |
| `log2()`         | Base-2 logarithm             | $y = \log_2(x)$                         | `y = x.log2()`         |
| `log10()`        | Base-10 logarithm            | $y = \log_{10}(x)$                      | `y = x.log10()`        |
| `log1p()`        | Log of (1 + x)               | $y = \ln(1 + x)$                        | `y = x.log1p()`        |
| `exp()`          | Exponential                  | $y = e^x$                               | `y = x.exp()`          |
| `exp2()`         | Power of 2                   | $y = 2^x$                               | `y = x.exp2()`         |
| `expm1()`        | Exponential minus 1          | $y = e^x - 1$                           | `y = x.expm1()`        |
| `floor()`        | Round down                   | $y = \lfloor x \rfloor$                 | `y = x.floor()`        |
| `ceil()`         | Round up                     | $y = \lceil x \rceil$                   | `y = x.ceil()`         |
| `round()`        | Round to nearest integer     | $y = \mathrm{round}(x)$                 | `y = x.round()`        |
| `trunc()`        | Truncate fractional part     | $y = \mathrm{trunc}(x)$                 | `y = x.trunc()`        |
| `sin()`          | Sine                         | $y = \sin(x)$                           | `y = x.sin()`          |
| `cos()`          | Cosine                       | $y = \cos(x)$                           | `y = x.cos()`          |
| `tan()`          | Tangent                      | $y = \tan(x)$                           | `y = x.tan()`          |
| `asin()`         | Inverse sine                 | $y = \arcsin(x)$                        | `y = x.asin()`         |
| `acos()`         | Inverse cosine               | $y = \arccos(x)$                        | `y = x.acos()`         |
| `atan()`         | Inverse tangent              | $y = \arctan(x)$                        | `y = x.atan()`         |
| `sinh()`         | Hyperbolic sine              | $y = \sinh(x)$                          | `y = x.sinh()`         |
| `cosh()`         | Hyperbolic cosine            | $y = \cosh(x)$                          | `y = x.cosh()`         |
| `tanh()`         | Hyperbolic tangent           | $y = \tanh(x)$                          | `y = x.tanh()`         |
| `asinh()`        | Inverse hyperbolic sine      | $y = \mathrm{asinh}(x)$                 | `y = x.asinh()`        |
| `acosh()`        | Inverse hyperbolic cosine    | $y = \mathrm{acosh}(x)$                 | `y = x.acosh()`        |
| `atanh()`        | Inverse hyperbolic tangent   | $y = \mathrm{atanh}(x)$                 | `y = x.atanh()`        |
| `step()`         | Heaviside step (0/1)         | $y = \mathbb{1}[x > 0]$                 | `y = x.step()`         |
| `erf()`          | Error function               | $y = \mathrm{erf}(x)$                   | `y = x.erf()`          |
| `erfc()`         | Complementary error function | $y = \mathrm{erfc}(x)$                  | `y = x.erfc()`         |
| `softmax()`      | Softmax over last dim        | $y_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$  | `y = x.softmax()`      |
| `sigmoid()`      | Logistic sigmoid             | $y = \frac{1}{1 + e^{-x}}$              | `y = x.sigmoid()`      |
| `hard_sigmoid()` | Piecewise linear sigmoid     | $y = \min(1, \max(0, \frac{x + 3}{6}))$ | `y = x.hard_sigmoid()` |
| `silu()`         | SiLU / Swish                 | $y = x \cdot \sigma(x)$                 | `y = x.silu()`         |
| `relu()`         | Rectified Linear Unit        | $y = \max(0,x)$                         | `y = x.relu()`         |
| `gelu()`         | Exact GELU                   | $y = x \cdot \Phi(x)$                   | `y = x.gelu()`         |
| `gelu_approx()`  | Fast approximate GELU        | $y \approx 0.5x(1+\tanh(\cdots))$       | `y = x.gelu_approx()`  |
---

## Binary Arithmetic

| Method                    | Operator | Description                                   | Math                                              | Example                            |
|---------------------------|----------|-----------------------------------------------|---------------------------------------------------|------------------------------------|
| `add()`                   | `+`      | Elementwise addition                          | $x+y$                                             | `x + y`                            |
| `sub()`                   | `-`      | Elementwise subtraction                       | $x-y$                                             | `x - y`                            |
| `mul()`                   | `*`      | Elementwise multiplication                    | $x\cdot y$                                        | `x * y`                            |
| `div()`                   | `/`      | Elementwise division                          | $\frac{x}{y}$                                     | `x / y`                            |
| `floordiv()`              | `//`     | Elementwise floor division                    | $\lfloor\frac{x}{y}\rfloor$                       | `x // y`                           |
| `mod()`                   | `%`      | Elementwise modulus                           | $x\bmod y$                                        | `x % y`                            |
| `pow()`                   | `**`     | Elementwise exponentiation                    | $x^y$                                             | `x ** y`                           |
| `matmul()`                | `@`      | Matrix multiplication                         | $XY$                                              | `x @ y`                            |
| `outer(y)`                | N/A      | Outer product of two 1D tensors               | $z_{ij}=x_i y_j$                                  | `z = x.outer(y)`                   |
| `Tensor.einsum(eq, *xs)`  | N/A      | Einstein summation over one or more tensors   | equation-defined contractions                     | `Tensor.einsum("ij,jk->ik", a, b)` |
| `scaled_matmul(w, scale)` | N/A      | Matrix multiplication with output/input scale | $XY\cdot s$ or implementation-defined scaled GEMM | `x.scaled_matmul(w, scale)`        |
| `min(y)`                  | N/A      | Elementwise minimum                           | $\min(x,y)$                                       | `x.min(y)`                         |
| `max(y)`                  | N/A      | Elementwise maximum                           | $\max(x,y)$                                       | `x.max(y)`                         |

## Comparison

| Method | Operator | Description                  | Example  |
|--------|----------|------------------------------|----------|
| `eq()` | `==`     | Elementwise equality         | `x == y` |
| `ne()` | `!=`     | Elementwise inequality       | `x != y` |
| `lt()` | `<`      | Elementwise less-than        | `x < y`  |
| `le()` | `<=`     | Elementwise less-or-equal    | `x <= y` |
| `gt()` | `>`      | Elementwise greater-than     | `x > y`  |
| `ge()` | `>=`     | Elementwise greater-or-equal | `x >= y` |

---

## Logical & Bitwise

| Method          | Operator | Description         | Math        | Example  |
|-----------------|----------|---------------------|-------------|----------|
| `logical_and()` | `&`      | Elementwise AND     | $x\land y$  | `x & y`  |
| `logical_or()`  | `\|`     | Elementwise OR      | $x\lor y$   | `x \| y` |
| `logical_xor()` | `^`      | Elementwise XOR     | $x\oplus y$ | `x ^ y`  |
| `logical_not()` | `~`      | Elementwise NOT     | $\lnot x$   | `~x`     |
| `bitwise_and()` | `&`      | Elementwise AND     | $x\land y$  | `x & y`  |
| `bitwise_or()`  | `\|`     | Bitwise OR          | $x\lor y$   | `x \| y` |
| `bitwise_xor()` | `^`      | Bitwise XOR         | $x\oplus y$ | `x ^ y`  |
| `bitwise_not()` | `~`      | Bitwise NOT         | $\lnot x$   | `~x`     |
| `bitwise_shl()` | `<<`     | Bitwise shift left  | $x\ll k$    | `x << 1` |
| `bitwise_shr()` | `>>`     | Bitwise shift right | $x\gg k$    | `x >> 1` |

---

## Sampling
| Method                        | Description                                    | Math                              | Example                      |
|-------------------------------|------------------------------------------------|-----------------------------------|------------------------------|
| `multinomial(k, replacement)` | Sample indices from a categorical distribution | $\Pr(i=m)=\frac{x_m}{\sum_j x_j}$ | `idx = probs.multinomial(k)` |

---

## Matrix Utilities

| Method   | Description             | Math     | Example    |
|----------|-------------------------|----------|------------|
| `tril()` | Lower-triangular matrix | $i\ge j$ | `x.tril()` |
| `triu()` | Upper-triangular matrix | $i\le j$ | `x.triu()` |
