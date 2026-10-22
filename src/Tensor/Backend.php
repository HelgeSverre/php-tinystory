<?php

declare(strict_types=1);

namespace TinyStory\Tensor;

use FFI\CData;
use InvalidArgumentException;
use NoDiscard;
use RuntimeException;

abstract class Backend
{
    abstract public BackendKind $kind { get; }

    abstract protected function allocate(int $count): array|CData;

    /** Copy into a fresh, validated destination; offsets and sizes count elements. */
    abstract protected function copyBuffer(Tensor $source, Tensor $destination, int $offset): void;

    /** Internal primitive dispatch. No model or training logic crosses this seam. */
    abstract protected function kernel(string $name, mixed ...$arguments): mixed;

    #[NoDiscard]
    final public function zeros(array $shape): Tensor
    {
        Tensor::validateShape($shape);

        return new Tensor($shape, $this->kind, $this->allocate(array_product($shape)));
    }

    #[NoDiscard]
    final public function fromArray(array $values, array $shape): Tensor
    {
        if (count($values) !== array_product($shape) || ! array_is_list($values)) {
            throw new InvalidArgumentException('Values do not match tensor shape.');
        }
        $tensor = $this->zeros($shape);
        foreach ($values as $i => $value) {
            $tensor->buffer[$i] = (float) $value;
        }

        return $tensor;
    }

    final protected function check(Tensor ...$tensors): void
    {
        foreach ($tensors as $tensor) {
            if ($tensor->kind !== $this->kind) {
                throw new InvalidArgumentException('Cannot mix tensor backends.');
            }
        }
    }

    final protected function sameShape(Tensor $a, Tensor $b): void
    {
        $this->check($a, $b);
        if ($a->shape !== $b->shape) {
            throw new InvalidArgumentException('Tensor shapes must match.');
        }
    }

    final protected function ids(array $ids, int $limit): void
    {
        if ($ids === [] || ! array_is_list($ids)) {
            throw new InvalidArgumentException('Token IDs must be a nonempty list.');
        }
        foreach ($ids as $id) {
            if (! is_int($id) || $id < 0 || $id >= $limit) {
                throw new InvalidArgumentException("Token index must be in [0, $limit).");
            }
        }
    }

    final public function values(Tensor $x): array
    {
        $this->check($x);
        if (is_array($x->buffer)) {
            return $x->buffer;
        }

        return array_values(unpack('g*', $this->bytes($x)));
    }

    /** Descending values from one matrix row, keyed by column; ties prefer lower columns. */
    final public function topK(Tensor $x, int $k, int $row = 0, ?int $exclude = null): array
    {
        $this->check($x);
        if (count($x->shape) !== 2 || $row < 0 || $row >= $x->shape[0] || $k < 1
            || ($exclude !== null && ($exclude < 0 || $exclude >= $x->shape[1]))) {
            throw new InvalidArgumentException('Top-k requires a valid matrix row, positive k, and optional column exclusion.');
        }
        $k = min($k, $x->shape[1] - (int) ($exclude !== null));
        if ($k === 0) {
            throw new InvalidArgumentException('Top-k must have at least one eligible column.');
        }

        return $this->selectTopK($x, $k, $row, $exclude);
    }

    protected function selectTopK(Tensor $x, int $k, int $row, ?int $exclude): array
    {
        $values = [];
        $width = $x->shape[1];
        for ($column = 0; $column < $width; $column++) {
            if ($column !== $exclude) {
                $value = (float) $x->buffer[$row * $width + $column];
                if (! is_finite($value)) {
                    throw new RuntimeException('Top-k requires finite values.');
                }
                $values[$column] = $value;
            }
        }
        arsort($values, SORT_NUMERIC);

        return array_slice($values, 0, $k, preserve_keys: true);
    }

    abstract public function bytes(Tensor $x): string;

    abstract public function fromBytes(string $bytes, array $shape): Tensor;

    final public function copy(Tensor $x): Tensor
    {
        $out = $this->zeros($x->shape);
        $this->addInto($out, $x);

        return $out;
    }

    final public function reshape(Tensor $x, array $shape): Tensor
    {
        $this->check($x);
        Tensor::validateShape($shape);
        if (array_product($shape) !== $x->size) {
            throw new InvalidArgumentException('Reshape must preserve element count.');
        }

        // Read-only view in the model. Native buffers share ownership; PHP arrays use CoW.
        return new Tensor($shape, $x->kind, $x->buffer);
    }

    /** Concatenate matrices without converting the driver's numeric representation. */
    final public function appendRows(Tensor $a, Tensor $b): Tensor
    {
        $this->check($a, $b);
        if (count($a->shape) !== 2 || count($b->shape) !== 2 || $a->shape[1] !== $b->shape[1]) {
            throw new InvalidArgumentException('Row concatenation requires matrices with the same width.');
        }
        $out = $this->zeros([$a->shape[0] + $b->shape[0], $a->shape[1]]);
        $this->copyBuffer($a, $out, 0);
        $this->copyBuffer($b, $out, $a->size);

        return $out;
    }

    /** Matrix multiplication, optionally batched; rank-2 operands broadcast over batches. */
    final public function matmul(Tensor $a, Tensor $b, bool $transposeA = false, bool $transposeB = false, ?Tensor $out = null, float $alpha = 1.0, float $beta = 0.0): Tensor
    {
        $this->check($a, $b);
        $rankA = count($a->shape);
        $rankB = count($b->shape);
        if (! in_array($rankA, [2, 3], true) || ! in_array($rankB, [2, 3], true)) {
            throw new InvalidArgumentException('Matmul expects rank 2 or rank 3 tensors.');
        }
        [$ar, $ac] = array_slice($a->shape, -2);
        [$br, $bc] = array_slice($b->shape, -2);
        [$m, $k] = $transposeA ? [$ac, $ar] : [$ar, $ac];
        [$bk, $n] = $transposeB ? [$bc, $br] : [$br, $bc];
        $ba = $rankA === 3 ? $a->shape[0] : 1;
        $bb = $rankB === 3 ? $b->shape[0] : 1;
        if ($k !== $bk || ($rankA === 3 && $rankB === 3 && $ba !== $bb)) {
            throw new InvalidArgumentException('Incompatible matrix multiplication dimensions.');
        }
        $batches = max($ba, $bb);
        $shape = max($rankA, $rankB) === 3 ? [$batches, $m, $n] : [$m, $n];
        $out ??= $this->zeros($shape);
        $this->check($out);
        $aliases = $out === $a || $out === $b || (is_object($out->buffer) && ($out->buffer === $a->buffer || $out->buffer === $b->buffer));
        if ($out->shape !== $shape || $aliases) {
            throw new InvalidArgumentException('Matmul output must have the expected shape and must not alias inputs.');
        }
        $this->kernel('gemm', $a, $b, $out, $batches, $m, $n, $k, (int) $transposeA, (int) $transposeB, $rankA === 3 ? $ar * $ac : 0, $rankB === 3 ? $br * $bc : 0, $alpha, $beta);

        return $out;
    }

    final public function add(Tensor $a, Tensor $b): Tensor
    {
        $out = $this->copy($a);
        $this->addInto($out, $b);

        return $out;
    }

    final public function addInto(Tensor $out, Tensor $x, float $alpha = 1.0): void
    {
        $this->sameShape($out, $x);
        $this->kernel('axpy', $out, $x, $out->size, $alpha);
    }

    final public function scale(Tensor $out, float $factor): void
    {
        $this->check($out);
        $this->kernel('scale', $out, $out->size, $factor);
    }

    final public function bias(Tensor $out, Tensor $bias): void
    {
        $this->check($out, $bias);
        $cols = array_last($out->shape);
        if ($bias->shape !== [$cols]) {
            throw new InvalidArgumentException('Bias width does not match.');
        }
        $this->kernel('bias', $out, $bias, intdiv($out->size, $cols), $cols);
    }

    final public function sumRows(Tensor $x, Tensor $out): void
    {
        $this->check($x, $out);
        $cols = array_last($x->shape);
        if ($out->shape !== [$cols]) {
            throw new InvalidArgumentException('Row sum width does not match.');
        }
        $this->kernel('sum_rows', $x, $out, intdiv($x->size, $cols), $cols);
    }

    final public function gather(Tensor $table, array $ids): Tensor
    {
        $this->check($table);
        if (count($table->shape) !== 2) {
            throw new InvalidArgumentException('Embedding table must be a matrix.');
        }
        $this->ids($ids, $table->shape[0]);
        $out = $this->zeros([count($ids), $table->shape[1]]);
        $this->kernel('gather', $table, $ids, $out, count($ids), $table->shape[1]);

        return $out;
    }

    final public function scatterAdd(Tensor $x, array $ids, Tensor $table): void
    {
        $this->check($x, $table);
        $this->ids($ids, $table->shape[0]);
        if (count($table->shape) !== 2 || $x->shape !== [count($ids), $table->shape[1]]) {
            throw new InvalidArgumentException('Scatter dimensions do not match.');
        }
        $this->kernel('scatter', $x, $ids, $table, count($ids), $table->shape[1]);
    }

    /** @return array{Tensor, Tensor, Tensor} */
    final public function norm(Tensor $x, Tensor $gain, Tensor $bias): array
    {
        $this->check($x, $gain, $bias);
        $width = array_last($x->shape);
        $rows = intdiv($x->size, $width);
        if ($gain->shape !== [$width] || $bias->shape !== [$width]) {
            throw new InvalidArgumentException('Layer norm parameters do not match width.');
        }
        $out = $this->zeros($x->shape);
        $mean = $this->zeros([$rows]);
        $rstd = $this->zeros([$rows]);
        $this->kernel('norm', $x, $gain, $bias, $out, $mean, $rstd, $rows, $width, 1e-5);

        return [$out, $mean, $rstd];
    }

    final public function normBackward(Tensor $dy, Tensor $x, Tensor $gain, Tensor $mean, Tensor $rstd, Tensor $dgain, Tensor $dbias): Tensor
    {
        $this->sameShape($dy, $x);
        $this->check($gain, $mean, $rstd, $dgain, $dbias);
        $width = array_last($x->shape);
        $rows = intdiv($x->size, $width);
        if ($gain->shape !== [$width] || $dgain->shape !== [$width] || $dbias->shape !== [$width] || $mean->shape !== [$rows] || $rstd->shape !== [$rows]) {
            throw new InvalidArgumentException('Layer norm backward dimensions do not match.');
        }
        $dx = $this->zeros($x->shape);
        $this->kernel('norm_backward', $dy, $x, $gain, $mean, $rstd, $dx, $dgain, $dbias, $rows, $width);

        return $dx;
    }

    final public function gelu(Tensor $x): Tensor
    {
        $this->check($x);
        $out = $this->zeros($x->shape);
        $this->kernel('gelu', $x, $out, $x->size);

        return $out;
    }

    final public function geluBackward(Tensor $dy, Tensor $x): Tensor
    {
        $this->sameShape($dy, $x);
        $out = $this->zeros($x->shape);
        $this->kernel('gelu_backward', $dy, $x, $out, $x->size);

        return $out;
    }

    final public function softmax(Tensor $x, int $causalLength = 0): Tensor
    {
        $this->check($x);
        $cols = array_last($x->shape);
        $rows = intdiv($x->size, $cols);
        if ($causalLength !== 0 && ($causalLength !== $cols || $rows % $cols !== 0)) {
            throw new InvalidArgumentException('Causal softmax requires square attention matrices.');
        }
        $out = $this->zeros($x->shape);
        $this->kernel('softmax', $x, $out, $rows, $cols, $causalLength);

        return $out;
    }

    final public function softmaxBackward(Tensor $dy, Tensor $p): Tensor
    {
        $this->sameShape($dy, $p);
        $cols = array_last($p->shape);
        $out = $this->zeros($p->shape);
        $this->kernel('softmax_backward', $dy, $p, $out, intdiv($p->size, $cols), $cols);

        return $out;
    }

    /** @return array{float, Tensor} */
    final public function crossEntropy(Tensor $logits, array $targets): array
    {
        $this->check($logits);
        if (count($logits->shape) !== 2 || count($targets) !== $logits->shape[0]) {
            throw new InvalidArgumentException('Loss targets must match logit rows.');
        }
        if (! array_is_list($targets)) {
            throw new InvalidArgumentException('Loss targets must be a list.');
        }
        if (in_array(-1, $targets, true)) {
            $selected = array_filter($targets, static fn ($target): bool => $target !== -1);
            $this->ids(array_values($selected), $logits->shape[1]);
            // Reuse generic gather/scatter on both drivers. Mean loss is over supervised rows only.
            [$loss, $selectedGradient] = $this->crossEntropy($this->gather($logits, array_keys($selected)), array_values($selected));
            $gradient = $this->zeros($logits->shape);
            $this->scatterAdd($selectedGradient, array_keys($selected), $gradient);

            return [$loss, $gradient];
        }
        $this->ids($targets, $logits->shape[1]);
        $gradient = $this->zeros($logits->shape);
        $loss = $this->kernel('cross_entropy', $logits, $targets, $gradient, ...$logits->shape);

        return [$loss, $gradient];
    }

    final public function heads(Tensor $x, int $batch, int $length, int $heads, bool $reverse = false): Tensor
    {
        $this->check($x);
        if (min($batch, $length, $heads) < 1 || $x->size % ($batch * $length * $heads) !== 0) {
            throw new InvalidArgumentException('Invalid attention head dimensions.');
        }
        $width = intdiv($x->size, $batch * $length * $heads);
        $flat = [$batch * $length, $heads * $width];
        $split = [$batch * $heads, $length, $width];
        if ($x->shape !== ($reverse ? $split : $flat)) {
            throw new InvalidArgumentException('Head permutation input shape does not match.');
        }
        $out = $this->zeros($reverse ? $flat : $split);
        $this->kernel('heads', $x, $out, $batch, $length, $heads, $width, (int) $reverse);

        return $out;
    }

    final public function adam(Tensor $p, Tensor $g, Tensor $m, Tensor $v, float $lr, int $step, float $decay, float $gradientScale): void
    {
        foreach ([$g, $m, $v] as $tensor) {
            $this->sameShape($p, $tensor);
        }
        if ($step < 1) {
            throw new InvalidArgumentException('Adam step must start at 1.');
        }
        $this->kernel('adam', $p, $g, $m, $v, $p->size, $lr, 0.9, 0.95, 1 - 0.9 ** $step, 1 - 0.95 ** $step, 1e-8, $decay, $gradientScale);
    }

    final public function squaredNorm(Tensor $x): float
    {
        $this->check($x);

        return $this->kernel('squared_norm', $x, $x->size);
    }
}
