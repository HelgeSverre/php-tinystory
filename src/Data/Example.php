<?php

declare(strict_types=1);

namespace TinyStory\Data;

/** A document or an instruction/completion pair, independent of its source format. */
final class Example
{
    public function __construct(public readonly string $completion, public readonly string $prompt = '')
    {
        if (trim($completion) === '') {
            throw new \InvalidArgumentException('An example needs a nonempty completion.');
        }
    }

    public string $text { get => $this->prompt.$this->completion; }

    // Different briefs for the same answer must stay in the same split.
    public string $hash { get => hash('sha256', trim($this->completion)); }
}
