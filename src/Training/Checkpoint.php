<?php

declare(strict_types=1);

namespace TinyStory\Training;

use RuntimeException;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;
use TinyStory\Model\ModelConfig;
use TinyStory\Support\Json;
use TinyStory\Tensor\Backend;

/** Versioned JSON metadata + little-endian float32 tensors; never PHP unserialize. */
final class Checkpoint
{
    public static function resolve(string $path): string
    {
        return is_file("$path/latest.json") ? Json::read("$path/latest.json")['checkpoint'] : $path;
    }

    public static function save(string $path, Decoder $model, AdamW $optimizer, Tokenizer $tokenizer, array $training): void
    {
        if ($optimizer->model !== $model || $tokenizer->size !== $model->config->vocabulary) {
            throw new RuntimeException('Checkpoint model, optimizer, and tokenizer must belong together.');
        }
        if (file_exists($path)) {
            throw new RuntimeException("Checkpoint already exists: $path");
        }
        $temporary = $path.'.partial-'.bin2hex(random_bytes(6));
        if (! mkdir($temporary, 0755, true)) {
            throw new RuntimeException("Cannot create checkpoint: $temporary");
        }
        $weights = fopen("$temporary/weights.f32", 'wb');
        $moments = fopen("$temporary/optimizer.f32", 'wb');
        if ($weights === false || $moments === false) {
            throw new RuntimeException('Cannot open checkpoint tensor files.');
        }
        $parameters = [];
        foreach ($model->parameters as $name => $parameter) {
            $parameters[] = ['name' => $name, 'shape' => $parameter->value->shape, 'decay' => $parameter->decay];
            self::write($weights, $model->backend->bytes($parameter->value));
            if ($optimizer->step > 0) {
                if (! isset($optimizer->moments[$name])) {
                    throw new RuntimeException("Missing optimizer state for $name");
                }
                foreach ($optimizer->moments[$name] as $state) {
                    self::write($moments, $model->backend->bytes($state));
                }
            }
        }
        if (! fflush($weights) || ! fflush($moments)) {
            throw new RuntimeException('Cannot flush checkpoint tensor files.');
        }
        fclose($weights);
        fclose($moments);
        Files::write("$temporary/tokenizer.json", $tokenizer->json());
        $metadata = [
            'format' => 'php-tinystory-checkpoint-v1',
            'model' => $model->config->toArray(),
            'parameters' => $parameters,
            'parameter_count' => $model->parameterCount,
            'optimizer_step' => $optimizer->step,
            'training' => $training,
            'sha256' => [
                'weights.f32' => hash_file('sha256', "$temporary/weights.f32"),
                'optimizer.f32' => hash_file('sha256', "$temporary/optimizer.f32"),
                'tokenizer.json' => $tokenizer->hash(),
            ],
        ];
        Files::write("$temporary/checkpoint.json", json_encode($metadata, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR)."\n");
        if (! rename($temporary, $path)) {
            throw new RuntimeException("Cannot publish checkpoint: $path");
        }
    }

    private static function write(mixed $stream, string $bytes): void
    {
        $offset = 0;
        while ($offset < strlen($bytes)) {
            $written = fwrite($stream, substr($bytes, $offset));
            if ($written === false || $written === 0) {
                throw new RuntimeException('Checkpoint write failed.');
            }
            $offset += $written;
        }
    }

    private static function read(mixed $stream, int $length): string
    {
        $bytes = '';
        while (strlen($bytes) < $length) {
            $part = fread($stream, $length - strlen($bytes));
            if ($part === false || $part === '') {
                throw new RuntimeException('Checkpoint tensor file is truncated.');
            }
            $bytes .= $part;
        }

        return $bytes;
    }

    /** @return array{Decoder, AdamW, Tokenizer, array} */
    public static function load(string $path, Backend $backend, bool $withOptimizer = true): array
    {
        $metadataPath = "$path/checkpoint.json";
        if (! is_file($metadataPath)) {
            throw new RuntimeException("Checkpoint metadata missing: $metadataPath");
        }
        $metadata = Json::read($metadataPath);
        if (($metadata['format'] ?? '') !== 'php-tinystory-checkpoint-v1') {
            throw new RuntimeException('Unsupported checkpoint format.');
        }
        foreach (['weights.f32', 'tokenizer.json', ...($withOptimizer ? ['optimizer.f32'] : [])] as $file) {
            if (! is_file("$path/$file") || hash_file('sha256', "$path/$file") !== ($metadata['sha256'][$file] ?? null)) {
                throw new RuntimeException("Checkpoint integrity check failed: $file");
            }
        }
        $config = new ModelConfig(...$metadata['model']);
        $tokenizer = "$path/tokenizer.json"
            |> file_get_contents(...)
            |> Tokenizer::fromJson(...);
        if ($tokenizer->size !== $config->vocabulary) {
            throw new RuntimeException('Checkpoint tokenizer and model vocabulary differ.');
        }
        $model = new Decoder($config, $backend, initialize: false);
        $expected = array_map(static fn ($p): array => ['name' => $p->name, 'shape' => $p->value->shape, 'decay' => $p->decay], array_values($model->parameters));
        if ($metadata['parameters'] !== $expected || $metadata['parameter_count'] !== $model->parameterCount) {
            throw new RuntimeException('Checkpoint parameter layout does not match the model.');
        }
        $weights = fopen("$path/weights.f32", 'rb');
        $moments = $withOptimizer ? fopen("$path/optimizer.f32", 'rb') : null;
        if ($weights === false || $moments === false) {
            throw new RuntimeException('Cannot open checkpoint tensor files.');
        }
        $optimizer = new AdamW($model);
        $optimizer->restoreStep($metadata['optimizer_step']);
        foreach ($model->parameters as $name => $parameter) {
            $shape = $parameter->value->shape;
            $bytes = $parameter->value->size * 4;
            $parameter->value->buffer = $backend->fromBytes(self::read($weights, $bytes), $shape)->buffer;
            if ($withOptimizer && $optimizer->step > 0) {
                $optimizer->moments[$name] = [
                    $backend->fromBytes(self::read($moments, $bytes), $shape),
                    $backend->fromBytes(self::read($moments, $bytes), $shape),
                ];
            }
        }
        if (fread($weights, 1) !== '' || ($withOptimizer && fread($moments, 1) !== '')) {
            throw new RuntimeException('Unexpected trailing checkpoint tensor bytes.');
        }
        fclose($weights);
        if ($withOptimizer) {
            fclose($moments);
        }

        return [$model, $optimizer, $tokenizer, $metadata['training']];
    }
}
