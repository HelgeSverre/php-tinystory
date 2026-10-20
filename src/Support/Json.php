<?php

declare(strict_types=1);

namespace TinyStory\Support;

use RuntimeException;

/** Configurations and manifests must contain a JSON object or array. */
final class Json
{
    public static function read(string $path): array
    {
        if (! is_file($path) || ! is_readable($path)) {
            throw new RuntimeException("Cannot read JSON file: $path");
        }

        return $path
            |> file_get_contents(...)
            |> self::decode(...);
    }

    public static function decode(string $json): array
    {
        $data = json_decode($json, true, flags: JSON_THROW_ON_ERROR);

        return is_array($data)
            ? $data
            : throw new RuntimeException('Expected a JSON object or array.');
    }
}
