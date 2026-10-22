<?php

declare(strict_types=1);

namespace TinyStory\Training;

use RuntimeException;
use TinyStory\Data\BatchDataset;
use TinyStory\Data\PreparedDataset;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;
use TinyStory\Support\Json;

final class Trainer
{
    private bool $stopping = false;

    private mixed $lock = null;

    private mixed $metrics = null;

    private int $lastSnapshotStep = -1;

    private readonly BatchDataset $train;

    private readonly BatchDataset $validation;

    private readonly string $manifestHash;

    private readonly string $sourceHash;

    public function __construct(
        public readonly Decoder $model,
        public readonly AdamW $optimizer,
        public readonly Tokenizer $tokenizer,
        public readonly TrainingConfig $config,
        public readonly Random $random,
        public readonly string $data,
        public readonly string $run,
        private readonly ?\Closure $report = null,
        ?string $expectedManifestHash = null,
        ?string $resumeFrom = null,
        private readonly array $initialization = [],
        private int $supervisedTokensSeen = 0,
    ) {
        if ($tokenizer->size !== $model->config->vocabulary || $optimizer->model !== $model) {
            throw new RuntimeException('Model, optimizer, and tokenizer do not match.');
        }
        $prepared = new PreparedDataset($data, $tokenizer);
        $this->manifestHash = $prepared->hash;
        if ($expectedManifestHash !== null && $this->manifestHash !== $expectedManifestHash) {
            throw new RuntimeException('Resume dataset differs from the checkpoint dataset.');
        }
        $this->train = $prepared->split('train', $model->config->context);
        $this->validation = $prepared->split('validation', $model->config->context);
        $this->sourceHash = self::sourceHash();
        if (! is_dir($run) && ! mkdir($run, 0755, true)) {
            throw new RuntimeException("Cannot create run directory: $run");
        }
        $this->lock = fopen("$run/train.lock", 'c');
        if ($this->lock === false || ! flock($this->lock, LOCK_EX | LOCK_NB)) {
            throw new RuntimeException('Another trainer already holds this run directory.');
        }
        if (is_file("$run/metrics.jsonl") && filesize("$run/metrics.jsonl") > 0) {
            $latest = is_file("$run/latest.json")
                ? Json::read("$run/latest.json")['checkpoint']
                : null;
            if ($resumeFrom === null || $latest === null || realpath($resumeFrom) !== realpath($latest)) {
                throw new RuntimeException('Existing run requires its latest checkpoint. Use a new run directory to branch from an older checkpoint.');
            }
            $this->lastSnapshotStep = $optimizer->step;
        }
        $this->metrics = fopen("$run/metrics.jsonl", 'ab');
        if ($this->metrics === false) {
            throw new RuntimeException('Cannot write training metrics.');
        }
    }

    private static function sourceHash(): string
    {
        $root = dirname(__DIR__, 2);
        $files = ["$root/native/tensor.c", "$root/native/tensor.h", "$root/composer.lock"];
        foreach (new \RecursiveIteratorIterator(new \RecursiveDirectoryIterator("$root/src")) as $file) {
            if ($file->isFile() && $file->getExtension() === 'php') {
                $files[] = $file->getPathname();
            }
        }
        sort($files);
        $hash = hash_init('sha256');
        foreach ($files as $file) {
            hash_update($hash, substr($file, strlen($root))."\0");
            hash_update_file($hash, $file);
        }

        return hash_final($hash);
    }

    public function requestStop(): void
    {
        $this->stopping = true;
    }

    private function emit(array $event): void
    {
        $event = ['time' => date(DATE_ATOM), 'step' => $this->optimizer->step] + $event;
        $line = json_encode($event, JSON_THROW_ON_ERROR);
        if (fwrite($this->metrics, $line."\n") !== strlen($line) + 1) {
            throw new RuntimeException('Cannot write metrics.');
        }
        fflush($this->metrics);
        Files::replace("$this->run/status.json", $line."\n");
        $this->report?->__invoke($event);
    }

    public static function validationLoss(Decoder $model, BatchDataset $dataset, int $batch, int $batches): float
    {
        return self::validationMetrics($model, $dataset, $batch, $batches)['loss'];
    }

    public static function supervisedCount(array $targets): int
    {
        return count($targets) - count(array_filter($targets, static fn (int $target): bool => $target === -1));
    }

    public static function validationMetrics(Decoder $model, BatchDataset $dataset, int $batch, int $batches): array
    {
        if (min($batch, $batches) < 1) {
            throw new RuntimeException('Validation counts must be positive.');
        }
        $random = new Random(20261020);
        $sum = 0.0;
        $tokens = 0;
        for ($i = 0; $i < $batches; $i++) {
            [$x, $y] = $dataset->batch($random, $batch, $model->config->context);
            $count = self::supervisedCount($y);
            $sum += $model->loss($x, $y, $batch, $model->config->context) * $count;
            $tokens += $count;
        }

        $loss = $sum / $tokens;

        return ['loss' => $loss, 'perplexity' => exp($loss), 'supervised_tokens' => $tokens, 'positions' => $batch * $batches * $model->config->context];
    }

    private function snapshot(): void
    {
        if ($this->lastSnapshotStep === $this->optimizer->step) {
            return;
        }
        $path = sprintf('%s/checkpoints/step-%07d', $this->run, $this->optimizer->step);
        Checkpoint::save($path, $this->model, $this->optimizer, $this->tokenizer, [
            'settings' => $this->config->toArray(),
            'rng_state' => $this->random->state,
            'data_directory' => realpath($this->data),
            'data_manifest_sha256' => $this->manifestHash,
            'source_sha256' => $this->sourceHash,
            'tokens_seen' => $this->optimizer->step * $this->config->batch * $this->config->accumulation * $this->model->config->context,
            'supervised_tokens_seen' => $this->supervisedTokensSeen,
            'initialization' => $this->initialization,
        ]);
        Files::replace("$this->run/latest.json", json_encode(['checkpoint' => realpath($path)], JSON_THROW_ON_ERROR)."\n");
        $this->lastSnapshotStep = $this->optimizer->step;
        $this->emit(['event' => 'checkpoint', 'path' => $path]);
    }

    private function evaluate(): void
    {
        $this->emit(['event' => 'validation'] + self::validationMetrics($this->model, $this->validation, $this->config->batch, $this->config->validationBatches));
        $sampler = new Sampler($this->model, $this->tokenizer);
        $samples = [];
        foreach ($this->config->samplePrompts as $index => $prompt) {
            $samples[] = ['prompt' => $prompt, 'seed' => 100 + $index, 'completion' => implode('', iterator_to_array($sampler->generate($prompt, 96, seed: 100 + $index)))];
        }
        Files::replace(sprintf('%s/samples-%07d.json', $this->run, $this->optimizer->step), json_encode($samples, JSON_PRETTY_PRINT | JSON_INVALID_UTF8_SUBSTITUTE | JSON_THROW_ON_ERROR)."\n");
    }

    /** stopAfter limits this invocation without changing the saved learning-rate horizon. */
    public function run(int $stopAfter = 0): void
    {
        if ($stopAfter < 0) {
            throw new RuntimeException('stop-after cannot be negative.');
        }
        $end = $stopAfter > 0 ? min($this->config->steps, $this->optimizer->step + $stopAfter) : $this->config->steps;
        $tokensPerStep = $this->config->batch * $this->config->accumulation * $this->model->config->context;
        $this->emit(['event' => 'started', 'pid' => getmypid(), 'backend' => $this->model->backend->kind->value, 'parameters' => $this->model->parameterCount, 'tokens_per_step' => $tokensPerStep, 'target_steps' => $this->config->steps, 'source_sha256' => $this->sourceHash]);
        try {
            if ($this->optimizer->step === 0) {
                $this->evaluate();
                $this->snapshot();
            }
            while ($this->optimizer->step < $end && ! $this->stopping) {
                $start = hrtime(true);
                $this->model->zeroGradients();
                $loss = 0.0;
                $batches = [];
                $supervised = 0;
                for ($micro = 0; $micro < $this->config->accumulation; $micro++) {
                    [$x, $y] = $this->train->batch($this->random, $this->config->batch, $this->model->config->context);
                    $count = self::supervisedCount($y);
                    $batches[] = [$x, $y, $count];
                    $supervised += $count;
                }
                foreach ($batches as [$x, $y, $count]) {
                    $weight = $count / $supervised;
                    $loss += $this->model->loss($x, $y, $this->config->batch, $this->model->config->context, backward: true, gradientScale: $weight) * $weight;
                }
                if (! is_finite($loss)) {
                    throw new RuntimeException('Non-finite loss; training stopped before update.');
                }
                $rate = $this->config->rate($this->optimizer->step + 1);
                $norm = $this->optimizer->update($rate, $this->config->weightDecay, $this->config->clip);
                $this->supervisedTokensSeen += $supervised;
                $seconds = (hrtime(true) - $start) / 1e9;
                $this->emit(['event' => 'train', 'loss' => $loss, 'learning_rate' => $rate, 'gradient_norm' => $norm, 'seconds' => $seconds, 'tokens_per_second' => $tokensPerStep / $seconds, 'tokens_seen' => $this->optimizer->step * $tokensPerStep, 'supervised_tokens' => $supervised, 'supervised_tokens_seen' => $this->supervisedTokensSeen, 'memory_mb' => memory_get_peak_usage(true) / 1e6]);
                if ($this->optimizer->step % $this->config->validateEvery === 0) {
                    $this->evaluate();
                }
                if ($this->optimizer->step % $this->config->checkpointEvery === 0) {
                    $this->snapshot();
                }
            }
            if ($this->optimizer->step % $this->config->validateEvery !== 0) {
                $this->evaluate();
            }
            $this->snapshot();
            $this->emit(['event' => $this->optimizer->step >= $this->config->steps ? 'completed' : 'stopped']);
        } catch (\Throwable $error) {
            // A partial accumulation must never be published as a resumable update.
            $this->emit(['event' => 'failed', 'error' => $error->getMessage()]);
            throw $error;
        }
    }

    public function __destruct()
    {
        if (is_resource($this->metrics)) {
            fclose($this->metrics);
        }
        if (is_resource($this->lock)) {
            flock($this->lock, LOCK_UN);
            fclose($this->lock);
        }
    }
}
