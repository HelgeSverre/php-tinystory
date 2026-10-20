<?php

declare(strict_types=1);

namespace TinyStory\Training;

use RuntimeException;

/** Small file operations shared by checkpoints and run metadata. */
final class Files
{
    public static function write(string $path, string $contents): void
    {
        if (file_put_contents($path, $contents) !== strlen($contents)) {
            throw new RuntimeException("Incomplete file write: $path");
        }
    }

    public static function replace(string $path, string $contents): void
    {
        $temporary = $path.'.partial-'.bin2hex(random_bytes(6));
        try {
            self::write($temporary, $contents);
            if (! rename($temporary, $path)) {
                throw new RuntimeException("Cannot publish file: $path");
            }
        } finally {
            if (is_file($temporary)) {
                unlink($temporary);
            }
        }
    }
}
