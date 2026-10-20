<?php

declare(strict_types=1);

namespace TinyStory\Tensor;

use InvalidArgumentException;
use LogicException;

/** Readable reference kernels. PHP uses double arithmetic; native uses float32. */
final class PhpBackend extends Backend
{
    public BackendKind $kind { get => BackendKind::Php; }

    protected function allocate(int $count): array
    {
        return array_fill(0, $count, 0.0);
    }

    protected function copyBuffer(Tensor $source, Tensor $destination, int $offset): void
    {
        foreach ($source->buffer as $index => $value) {
            $destination->buffer[$offset + $index] = $value;
        }
    }

    public function bytes(Tensor $x): string
    {
        $this->check($x);
        $bytes = '';
        foreach (array_chunk($x->buffer, 4096) as $chunk) {
            $bytes .= pack('g*', ...$chunk);
        }

        return $bytes;
    }

    public function fromBytes(string $bytes, array $shape): Tensor
    {
        if (strlen($bytes) !== array_product($shape) * 4) {
            throw new InvalidArgumentException('Float32 payload does not match tensor shape.');
        }

        return $this->fromArray(array_values(unpack('g*', $bytes)), $shape);
    }

    protected function kernel(string $name, mixed ...$args): mixed
    {
        switch ($name) {
            case 'gemm':
                [$at, $bt, $ct, $batches, $m, $n, $k, $ta, $tb, $sa, $sb, $alpha, $beta] = $args;
                $a = $at->buffer;
                $b = $bt->buffer;
                $out = &$ct->buffer;
                for ($batch = 0; $batch < $batches; $batch++) {
                    for ($row = 0; $row < $m; $row++) {
                        for ($col = 0; $col < $n; $col++) {
                            $sum = 0.0;
                            for ($inner = 0; $inner < $k; $inner++) {
                                $ai = $batch * $sa + ($ta ? $inner * $m + $row : $row * $k + $inner);
                                $bi = $batch * $sb + ($tb ? $col * $k + $inner : $inner * $n + $col);
                                $sum += $a[$ai] * $b[$bi];
                            }
                            $i = ($batch * $m + $row) * $n + $col;
                            $out[$i] = $alpha * $sum + $beta * $out[$i];
                        }
                    }
                }
                break;
            case 'axpy':
                [$out, $x, $n, $alpha] = $args;
                for ($i = 0; $i < $n; $i++) {
                    $out->buffer[$i] += $alpha * $x->buffer[$i];
                }
                break;
            case 'scale':
                [$out, $n, $factor] = $args;
                for ($i = 0; $i < $n; $i++) {
                    $out->buffer[$i] *= $factor;
                }
                break;
            case 'bias':
                [$out, $bias, $rows, $cols] = $args;
                for ($r = 0; $r < $rows; $r++) {
                    for ($c = 0; $c < $cols; $c++) {
                        $out->buffer[$r * $cols + $c] += $bias->buffer[$c];
                    }
                }
                break;
            case 'sum_rows':
                [$x, $out, $rows, $cols] = $args;
                for ($r = 0; $r < $rows; $r++) {
                    for ($c = 0; $c < $cols; $c++) {
                        $out->buffer[$c] += $x->buffer[$r * $cols + $c];
                    }
                }
                break;
            case 'gather':
            case 'scatter':
                [$x, $ids, $out, $count, $width] = $args;
                for ($i = 0; $i < $count; $i++) {
                    for ($c = 0; $c < $width; $c++) {
                        if ($name === 'gather') {
                            $out->buffer[$i * $width + $c] = $x->buffer[$ids[$i] * $width + $c];
                        } else {
                            $out->buffer[$ids[$i] * $width + $c] += $x->buffer[$i * $width + $c];
                        }
                    }
                }
                break;
            case 'norm':
                [$x, $gain, $bias, $out, $mean, $rstd, $rows, $width, $epsilon] = $args;
                for ($r = 0; $r < $rows; $r++) {
                    $mu = $variance = 0.0;
                    for ($c = 0; $c < $width; $c++) {
                        $mu += $x->buffer[$r * $width + $c];
                    }
                    $mu /= $width;
                    for ($c = 0; $c < $width; $c++) {
                        $variance += ($x->buffer[$r * $width + $c] - $mu) ** 2;
                    }
                    $mean->buffer[$r] = $mu;
                    $rstd->buffer[$r] = 1 / sqrt($variance / $width + $epsilon);
                    for ($c = 0; $c < $width; $c++) {
                        $out->buffer[$r * $width + $c] = ($x->buffer[$r * $width + $c] - $mu) * $rstd->buffer[$r] * $gain->buffer[$c] + $bias->buffer[$c];
                    }
                }
                break;
            case 'norm_backward':
                [$dy, $x, $gain, $mean, $rstd, $dx, $dgain, $dbias, $rows, $width] = $args;
                for ($r = 0; $r < $rows; $r++) {
                    $sum = $normalizedSum = 0.0;
                    for ($c = 0; $c < $width; $c++) {
                        $i = $r * $width + $c;
                        $normalized = ($x->buffer[$i] - $mean->buffer[$r]) * $rstd->buffer[$r];
                        $d = $dy->buffer[$i] * $gain->buffer[$c];
                        $sum += $d;
                        $normalizedSum += $d * $normalized;
                        $dgain->buffer[$c] += $dy->buffer[$i] * $normalized;
                        $dbias->buffer[$c] += $dy->buffer[$i];
                    }
                    for ($c = 0; $c < $width; $c++) {
                        $i = $r * $width + $c;
                        $normalized = ($x->buffer[$i] - $mean->buffer[$r]) * $rstd->buffer[$r];
                        $dx->buffer[$i] = $rstd->buffer[$r] * ($dy->buffer[$i] * $gain->buffer[$c] - $sum / $width - $normalized * $normalizedSum / $width);
                    }
                }
                break;
            case 'gelu':
            case 'gelu_backward':
                if ($name === 'gelu') {
                    [$x, $out, $n] = $args;
                } else {
                    [$dy, $x, $out, $n] = $args;
                }
                for ($i = 0; $i < $n; $i++) {
                    $v = $x->buffer[$i];
                    $t = tanh(sqrt(2 / M_PI) * ($v + 0.044715 * $v ** 3));
                    $out->buffer[$i] = $name === 'gelu'
                        ? 0.5 * $v * (1 + $t)
                        : $dy->buffer[$i] * (0.5 * (1 + $t) + 0.5 * $v * (1 - $t * $t) * sqrt(2 / M_PI) * (1 + 3 * 0.044715 * $v * $v));
                }
                break;
            case 'softmax':
                [$x, $out, $rows, $cols, $causalLength] = $args;
                for ($r = 0; $r < $rows; $r++) {
                    $limit = $causalLength ? $r % $causalLength + 1 : $cols;
                    $max = -INF;
                    for ($c = 0; $c < $limit; $c++) {
                        $max = max($max, $x->buffer[$r * $cols + $c]);
                    }
                    $sum = 0.0;
                    for ($c = 0; $c < $limit; $c++) {
                        $sum += $out->buffer[$r * $cols + $c] = exp($x->buffer[$r * $cols + $c] - $max);
                    }
                    for ($c = 0; $c < $cols; $c++) {
                        $out->buffer[$r * $cols + $c] = $c < $limit ? $out->buffer[$r * $cols + $c] / $sum : 0.0;
                    }
                }
                break;
            case 'softmax_backward':
                [$dy, $p, $dx, $rows, $cols] = $args;
                for ($r = 0; $r < $rows; $r++) {
                    $dot = 0.0;
                    for ($c = 0; $c < $cols; $c++) {
                        $dot += $dy->buffer[$r * $cols + $c] * $p->buffer[$r * $cols + $c];
                    }
                    for ($c = 0; $c < $cols; $c++) {
                        $i = $r * $cols + $c;
                        $dx->buffer[$i] = $p->buffer[$i] * ($dy->buffer[$i] - $dot);
                    }
                }
                break;
            case 'cross_entropy':
                [$x, $targets, $gradient, $rows, $cols] = $args;
                $loss = 0.0;
                for ($r = 0; $r < $rows; $r++) {
                    $max = -INF;
                    for ($c = 0; $c < $cols; $c++) {
                        $max = max($max, $x->buffer[$r * $cols + $c]);
                    }
                    $sum = 0.0;
                    for ($c = 0; $c < $cols; $c++) {
                        $sum += $gradient->buffer[$r * $cols + $c] = exp($x->buffer[$r * $cols + $c] - $max);
                    }
                    $loss += log($sum) + $max - $x->buffer[$r * $cols + $targets[$r]];
                    for ($c = 0; $c < $cols; $c++) {
                        $i = $r * $cols + $c;
                        $gradient->buffer[$i] = ($gradient->buffer[$i] / $sum - (int) ($c === $targets[$r])) / $rows;
                    }
                }

                return $loss / $rows;
            case 'heads':
                [$x, $out, $batch, $length, $heads, $width, $reverse] = $args;
                for ($b = 0; $b < $batch; $b++) {
                    for ($t = 0; $t < $length; $t++) {
                        for ($h = 0; $h < $heads; $h++) {
                            for ($d = 0; $d < $width; $d++) {
                                $flat = (($b * $length + $t) * $heads + $h) * $width + $d;
                                $split = (($b * $heads + $h) * $length + $t) * $width + $d;
                                $out->buffer[$reverse ? $flat : $split] = $x->buffer[$reverse ? $split : $flat];
                            }
                        }
                    }
                }
                break;
            case 'adam':
                [$p, $g, $m, $v, $n, $lr, $b1, $b2, $c1, $c2, $epsilon, $decay, $scale] = $args;
                for ($i = 0; $i < $n; $i++) {
                    $grad = $g->buffer[$i] * $scale;
                    $m->buffer[$i] = $b1 * $m->buffer[$i] + (1 - $b1) * $grad;
                    $v->buffer[$i] = $b2 * $v->buffer[$i] + (1 - $b2) * $grad * $grad;
                    $p->buffer[$i] -= $lr * (($m->buffer[$i] / $c1) / (sqrt($v->buffer[$i] / $c2) + $epsilon) + $decay * $p->buffer[$i]);
                }
                break;
            case 'squared_norm':
                [$x, $n] = $args;
                $sum = 0.0;
                for ($i = 0; $i < $n; $i++) {
                    $sum += $x->buffer[$i] ** 2;
                }

                return $sum;
            default:
                throw new LogicException("Unknown tensor primitive: $name");
        }

        return null;
    }
}
