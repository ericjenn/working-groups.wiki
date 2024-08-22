# Preamble

(This section is for information only. It is *not* part of the
specification.)

### Specification principles

The specification is written with the following *principles* in mind.
Note that these principles will eventually be replaced by the industrial
needs that will be captured in phase 1 of our work.

1.  We are only concerned with the syntactic and semantics elements
    concerning the **inference**. All ONNX constructs dealing with
    training are out of the scope of the Safety-Related Standard.

2.  We distinguish an *informal* and a *formal* specification. The
    *informal* part is aimed at facilitating the understanding of the
    ONNX construct (e.g., operator). It may be incomplete, as far as it
    is clearly indicated. Conversely, the *formal* specification shall
    be absolutely complete and non ambiguous.

3.  Using mathematical formalism shall be avoided if not required. Since
    we are essentially[^1] targeting data and computer scientists, using
    a very cryptic -- yet perfectly well defined and mathematically
    grounded -- notation may reveal being error prone and, consequently,
    counter effective.

4.  The specification can rely on a formal language, as far as this
    language does not violate rule (2) above.

### Open questions

1.  Can't we use the ONNX reference implementation and complete it,
    clarify it, rather than writing something completely new? Indeed,
    wouldn't it be simpler and possibly more efficient and less error
    prone to provide a well-documented (and reviewed) Python
    implementation rather than re-implementing things using a specific
    (possibly formal) language? In particular, the semantics must be
    defined with respect to a actual ONNX model (i.e., a protobuf file).

2.  What do we plan to do with the formal specification?

3.  Would it be wise to define a textual representation of an ONNX model
    in order to simplify specifying the formal semantics?

### References

-   About Why3, used to write the formal specification, see
    <https://www.why3.org/>.

-   About the ONNX semantics, see the "[Open Neural Network Exchange
    Intermediate Representation
    Specification](https://onnx.ai/onnx/repo-docs/IR.html)". This
    document does not really explain in details how the graph is
    executed, but the execution semantics is basically to (i) sort the
    operators topologically, (ii) execute each operator.

# Conventions

-   Notation $X.H$ (resp. $X.W$) denotes the *height* (resp. *width*) of
    tensor $X$.

-   "height" (resp. "width") denotes the first (resp. second) spatial
    axis.

-   inputs, outputs and attributes are represented using a non-serif
    font (e.g., `pads`).

# `conv` operator

### Restrictions

The following limitations apply to the `conv` operator of the
safety-related profile:

-   the number of spatial axes of the tensors is equal to 2.

-   there is no grouping (i.e., $\mbox{\texttt{group}}=1$), so the
    `conv` operator does a standard convolution.

In the rest of the document, restrictions with respect to the ONNX
standard `conv` operator are indicated in the text with the tag.

### Signature

`Y = conv(X,W,[B])`

where

-   `Y` is the output tensor of the convolution

-   `X` is the input tensor to be convoluted with the convolution kernel
    `W`

-   `W` is the convolution kernel

-   `B` is the optional bias to be added to the result of the
    convolution.

### Specification for data types: `Y` : real, `X`: real, `W`: real, `B`: real

#### Informal specification

The `conv` operator computes the convolution of the input tensor `X`
with the "filter", or "kernel", `W` and adds bias `B` to the result.

A simplified mathematical definition of the operator is given hereafter
for the 2D case, without padding and with $\mbox{\texttt{group}}=1$ .
The formal specification is given in
Section [3.5](#sec:conv_formal){reference-type="ref"
reference="sec:conv_formal"}. When considering padding, the same formula
applies, in which `X` is represents the padded version of the actual
input `X`.

$$\begin{gathered}
    \mbox{\texttt{Y}}[b, c, m, n] = \sum_{c_i=0}^{W.C_{in}-1} \sum_{k_h=0}^{W.H-1} \sum_{k_w=0}^{W.W-1} \\ (\mbox{\texttt{X}}[b,c_i,m \cdot \mbox{\texttt{strides[0]}}+k_h\cdot \mbox{\texttt{dilation[0]}}, n \cdot \mbox{\texttt{strides[1]}}+k_w\cdot \mbox{\texttt{dilations[1]}}] \times \mbox{\texttt{W}}[c, c_i, k_h, k_w]) \\ + \mbox{\texttt{B}}[c_i]
\end{gathered}$$

Where

-   $b$ is the batch index in $[0,Y.B-1]$ and $Y.B$ is the batch size of
    the output `Y`

-   $c$ is the data channel in $[0,Y.C-1]$ and $Y.C$ is the number of
    data channels of the output `Y`

-   $m$ in $[0,Y.H-1]$ (resp. $n$ in $[0,Y.W-1]$) is the index of the
    first (resp. second) spatial axis of the output `Y`

-   $W.C_{in}$ is the number of input channels of kernel `W`

-   $W.H$ and $W.W$ are the sizes of the two spatial axis of tensor `W`

-   attributes `strides` and `dilations` are described later in this
    section.
