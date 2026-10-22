<?php

declare(strict_types=1);

namespace TinyStory\Evaluation;

/** Literal constraint checks only: these do not grade plot, grammar, or general instruction following. */
final class InstructionChecks
{
    public static function score(string $prompt, string $completion): array
    {
        $words = [];
        if (preg_match('/^Words:[ \t]*(.+)$/m', $prompt, $match)) {
            foreach (explode(',', trim($match[1])) as $word) {
                $word = trim($word);
                if ($word !== '') {
                    $words[$word] = (bool) preg_match('/(?<![\p{L}\p{N}_])'.preg_quote($word, '/').'(?![\p{L}\p{N}_])/iu', $completion);
                }
            }
        }
        $sentence = null;
        $sentencePresent = null;
        if (preg_match('/^(?:Random sentence|Sentence):[ \t]*(.+)$/m', $prompt, $match)) {
            $sentence = trim($match[1]);
            $sentencePresent = str_contains(self::normalize($completion), self::normalize($sentence));
        }

        return [
            'words' => $words,
            'all_words' => $words === [] ? null : ! in_array(false, $words, true),
            'required_sentence' => $sentence,
            'sentence_present' => $sentencePresent,
        ];
    }

    private static function normalize(string $text): string
    {
        // Byte-fallback sampling can end with an incomplete UTF-8 sequence.
        return preg_replace('/\s+/u', ' ', trim($text)) ?? preg_replace('/\s+/', ' ', trim($text));
    }
}
