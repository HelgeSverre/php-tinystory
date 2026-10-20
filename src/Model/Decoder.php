<?php

declare(strict_types=1);

namespace TinyStory\Model;

use InvalidArgumentException;
use TinyStory\Tensor\Backend;
use TinyStory\Tensor\Tensor;
use TinyStory\Training\Random;

/** A pre-normalized, causal GPT decoder. Every graph edge and gradient lives here. */
final class Decoder
{
    /** @var array<string, Parameter> */
    public private(set) array $parameters = [];

    public int $parameterCount {
        get => array_sum(array_map(static fn (Parameter $p): int => $p->value->size, $this->parameters));
    }

    public function __construct(
        public readonly ModelConfig $config,
        public readonly Backend $backend,
        int $seed = 42,
        bool $initialize = true,
    ) {
        $rng = new Random($seed);
        $d = $config->width;
        $this->parameter('token', [$config->vocabulary, $d], $rng, $initialize);
        $this->parameter('position', [$config->context, $d], $rng, $initialize);
        for ($layer = 0; $layer < $config->layers; $layer++) {
            $prefix = "blocks.$layer";
            foreach (['ln1', 'ln2'] as $norm) {
                $this->parameter("$prefix.$norm.gain", [$d], $rng, $initialize, fill: 1.0);
                $this->parameter("$prefix.$norm.bias", [$d], $rng, $initialize, fill: 0.0);
            }
            foreach (['q', 'k', 'v', 'attention', 'up', 'down'] as $linear) {
                $in = $linear === 'down' ? $config->hidden : $d;
                $out = $linear === 'up' ? $config->hidden : $d;
                $scale = in_array($linear, ['attention', 'down'], true) ? 0.02 / sqrt(2 * $config->layers) : 0.02;
                $this->parameter("$prefix.$linear.weight", [$in, $out], $rng, $initialize, std: $scale);
                $this->parameter("$prefix.$linear.bias", [$out], $rng, $initialize, fill: 0.0);
            }
        }
        $this->parameter('final.gain', [$d], $rng, $initialize, fill: 1.0);
        $this->parameter('final.bias', [$d], $rng, $initialize, fill: 0.0);
    }

    private function parameter(string $name, array $shape, Random $rng, bool $initialize, ?float $fill = null, float $std = 0.02): void
    {
        $value = $this->backend->zeros($shape);
        if ($initialize) {
            $count = $value->size;
            for ($i = 0; $i < $count; $i++) {
                $value->buffer[$i] = $fill ?? $rng->normal() * $std;
            }
        }
        $this->parameters[$name] = new Parameter($name, $value, count($shape) === 2, $this->backend);
    }

    private function value(string $name): Tensor
    {
        return $this->parameters[$name]->value;
    }

    private function gradient(string $name): Tensor
    {
        return $this->parameters[$name]->gradient;
    }

    public function zeroGradients(): void
    {
        foreach ($this->parameters as $parameter) {
            $this->backend->scale($parameter->gradient, 0.0);
        }
    }

    private function linear(string $name, Tensor $x): Tensor
    {
        $out = $this->backend->matmul($x, $this->value("$name.weight"));
        $this->backend->bias($out, $this->value("$name.bias"));

        return $out;
    }

    private function linearBackward(string $name, Tensor $x, Tensor $dy): Tensor
    {
        $b = $this->backend;
        $b->matmul($x, $dy, transposeA: true, out: $this->gradient("$name.weight"), beta: 1.0);
        $b->sumRows($dy, $this->gradient("$name.bias"));

        return $b->matmul($dy, $this->value("$name.weight"), transposeB: true);
    }

    private function norm(string $name, Tensor $x): array
    {
        return $this->backend->norm($x, $this->value("$name.gain"), $this->value("$name.bias"));
    }

    private function normBackward(string $name, Tensor $dy, Tensor $x, Tensor $mean, Tensor $rstd): Tensor
    {
        return $this->backend->normBackward($dy, $x, $this->value("$name.gain"), $mean, $rstd, $this->gradient("$name.gain"), $this->gradient("$name.bias"));
    }

    public function forward(array $tokens, int $batch, int $length, bool $training = true): ForwardPass
    {
        if ($batch < 1 || $length < 1 || $length > $this->config->context || count($tokens) !== $batch * $length) {
            throw new InvalidArgumentException('Input token count must equal batch × length, within model context.');
        }
        $b = $this->backend;
        $positions = array_merge(...array_fill(0, $batch, range(0, $length - 1)));
        $x = $b->add($b->gather($this->value('token'), $tokens), $b->gather($this->value('position'), $positions));
        $blocks = [];
        $heads = $this->config->heads;
        $scale = 1 / sqrt($this->config->headWidth);

        for ($layer = 0; $layer < $this->config->layers; $layer++) {
            $prefix = "blocks.$layer";
            [$normalized, $mean1, $rstd1] = $this->norm("$prefix.ln1", $x);
            $q = $b->heads($this->linear("$prefix.q", $normalized), $batch, $length, $heads);
            $k = $b->heads($this->linear("$prefix.k", $normalized), $batch, $length, $heads);
            $v = $b->heads($this->linear("$prefix.v", $normalized), $batch, $length, $heads);
            $scores = $b->matmul($q, $k, transposeB: true, alpha: $scale);
            $probabilities = $b->softmax($scores, causalLength: $length);
            $merged = $b->heads($b->matmul($probabilities, $v), $batch, $length, $heads, reverse: true);
            $residual = $b->add($x, $this->linear("$prefix.attention", $merged));
            [$normalized2, $mean2, $rstd2] = $this->norm("$prefix.ln2", $residual);
            $up = $this->linear("$prefix.up", $normalized2);
            $activated = $b->gelu($up);
            $out = $b->add($residual, $this->linear("$prefix.down", $activated));
            if ($training) {
                $blocks[] = compact('x', 'normalized', 'mean1', 'rstd1', 'q', 'k', 'v', 'probabilities', 'merged', 'residual', 'normalized2', 'mean2', 'rstd2', 'up', 'activated');
            }
            $x = $out;
        }
        [$hidden, $mean, $rstd] = $this->norm('final', $x);
        // Tied embedding: the same parameter participates in input lookup and output projection.
        $logits = $b->matmul($hidden, $this->value('token'), transposeB: true);
        $tape = $training ? compact('tokens', 'positions', 'batch', 'length', 'blocks', 'x', 'hidden', 'mean', 'rstd') : null;

        return new ForwardPass($logits, $tape);
    }

    public function backward(ForwardPass $pass, Tensor $dLogits): void
    {
        $tape = $pass->consumeTape();
        ['tokens' => $tokens, 'positions' => $positions, 'batch' => $batch, 'length' => $length] = $tape;
        $b = $this->backend;
        $heads = $this->config->heads;
        $scale = 1 / sqrt($this->config->headWidth);
        $dHidden = $b->matmul($dLogits, $this->value('token'));
        $b->matmul($dLogits, $tape['hidden'], transposeA: true, out: $this->gradient('token'), beta: 1.0);
        $dy = $this->normBackward('final', $dHidden, $tape['x'], $tape['mean'], $tape['rstd']);

        for ($layer = $this->config->layers - 1; $layer >= 0; $layer--) {
            $prefix = "blocks.$layer";
            $c = $tape['blocks'][$layer];
            $dActivated = $this->linearBackward("$prefix.down", $c['activated'], $dy);
            $dUp = $b->geluBackward($dActivated, $c['up']);
            $dNormalized2 = $this->linearBackward("$prefix.up", $c['normalized2'], $dUp);
            $dResidual = $b->add($dy, $this->normBackward("$prefix.ln2", $dNormalized2, $c['residual'], $c['mean2'], $c['rstd2']));
            $dMerged = $this->linearBackward("$prefix.attention", $c['merged'], $dResidual);
            $dContext = $b->heads($dMerged, $batch, $length, $heads);
            $dProbabilities = $b->matmul($dContext, $c['v'], transposeB: true);
            $dV = $b->matmul($c['probabilities'], $dContext, transposeA: true);
            $dScores = $b->softmaxBackward($dProbabilities, $c['probabilities']);
            $dQ = $b->matmul($dScores, $c['k'], alpha: $scale);
            $dK = $b->matmul($dScores, $c['q'], transposeA: true, alpha: $scale);
            $dNormalized = null;
            foreach (['q' => $dQ, 'k' => $dK, 'v' => $dV] as $projection => $gradient) {
                $flat = $b->heads($gradient, $batch, $length, $heads, reverse: true);
                $part = $this->linearBackward("$prefix.$projection", $c['normalized'], $flat);
                if ($dNormalized === null) {
                    $dNormalized = $part;
                } else {
                    $b->addInto($dNormalized, $part);
                }
            }
            $dy = $b->add($dResidual, $this->normBackward("$prefix.ln1", $dNormalized, $c['x'], $c['mean1'], $c['rstd1']));
        }
        $b->scatterAdd($dy, $tokens, $this->gradient('token'));
        $b->scatterAdd($dy, $positions, $this->gradient('position'));
    }

    public function loss(array $tokens, array $targets, int $batch, int $length, bool $backward = false, float $gradientScale = 1.0): float
    {
        $pass = $this->forward($tokens, $batch, $length, training: $backward);
        [$loss, $gradient] = $this->backend->crossEntropy($pass->logits, $targets);
        if ($backward) {
            if ($gradientScale !== 1.0) {
                $this->backend->scale($gradient, $gradientScale);
            }
            $this->backward($pass, $gradient);
        }

        return $loss;
    }
}
