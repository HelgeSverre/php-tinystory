<?php

declare(strict_types=1);

namespace TinyStory\Model;

use InvalidArgumentException;
use NoDiscard;
use TinyStory\Tensor\Tensor;

/** One generation session. Model weights must stay fixed for its lifetime. */
final class Inference
{
    /** @var list<int> */
    private array $tokens = [];

    /** @var array<int, array{Tensor, Tensor}> Unsplit key/value rows per block. */
    private array $cache = [];

    public function __construct(private readonly Decoder $model) {}

    /** Consume one token and return the vocabulary logits for the following token. */
    #[NoDiscard]
    public function next(int $token): Tensor
    {
        $config = $this->model->config;
        if ($token < 0 || $token >= $config->vocabulary) {
            throw new InvalidArgumentException('Token is outside the model vocabulary.');
        }
        $position = count($this->tokens);
        $this->tokens[] = $token;
        $b = $this->model->backend;

        if ($position === $config->context) {
            // Sliding the window changes every learned position embedding. Old keys
            // and values are no longer valid, so preserve full-forward semantics.
            array_shift($this->tokens);
            $this->cache = [];
            $pass = $this->model->forward($this->tokens, 1, $config->context, training: false);

            return $b->gather($pass->logits, [$config->context - 1]);
        }

        $x = $b->add($b->gather($this->value('token'), [$token]), $b->gather($this->value('position'), [$position]));
        $length = $position + 1;
        $heads = $config->heads;
        $scale = 1 / sqrt($config->headWidth);
        for ($layer = 0; $layer < $config->layers; $layer++) {
            $prefix = "blocks.$layer";
            $normalized = $this->norm("$prefix.ln1", $x);
            $q = $b->heads($this->linear("$prefix.q", $normalized), 1, 1, $heads);
            $k = $this->linear("$prefix.k", $normalized);
            $v = $this->linear("$prefix.v", $normalized);
            if (isset($this->cache[$layer])) {
                [$previousK, $previousV] = $this->cache[$layer];
                $k = $b->appendRows($previousK, $k);
                $v = $b->appendRows($previousV, $v);
            }
            $this->cache[$layer] = [$k, $v];
            $scores = $b->matmul($q, $b->heads($k, 1, $length, $heads), transposeB: true, alpha: $scale);
            // Every cached row precedes this query; there are no future rows to mask.
            $probabilities = $b->softmax($scores);
            $attended = $b->matmul($probabilities, $b->heads($v, 1, $length, $heads));
            $merged = $b->heads($attended, 1, 1, $heads, reverse: true);
            $residual = $b->add($x, $this->linear("$prefix.attention", $merged));
            $normalized2 = $this->norm("$prefix.ln2", $residual);
            $activated = $b->gelu($this->linear("$prefix.up", $normalized2));
            $x = $b->add($residual, $this->linear("$prefix.down", $activated));
        }

        return $b->matmul($this->norm('final', $x), $this->value('token'), transposeB: true);
    }

    private function value(string $name): Tensor
    {
        return $this->model->parameters[$name]->value;
    }

    private function linear(string $name, Tensor $x): Tensor
    {
        $out = $this->model->backend->matmul($x, $this->value("$name.weight"));
        $this->model->backend->bias($out, $this->value("$name.bias"));

        return $out;
    }

    private function norm(string $name, Tensor $x): Tensor
    {
        return $this->model->backend->norm($x, $this->value("$name.gain"), $this->value("$name.bias"))[0];
    }
}
