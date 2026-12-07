mkdir -p audio/turn_taking

BASE="https://huggingface.co/datasets/IngCrowd/japanese-themed-dialogue/resolve/main"

for i in $(seq -w 1 10); do
    NAME="japanese-themed-dialogue${i}"

    curl -fL --retry 3 \
        "$BASE/$NAME/${NAME}_audio.wav" \
        -o "/tmp/${NAME}.wav" || continue

    ffmpeg -y \
        -ss 60 \
        -i "/tmp/${NAME}.wav" \
        -t 120 \
        -ar 16000 -ac 1 -c:a pcm_s16le \
        "audio/turn_taking/sample${i}.wav"

    rm "/tmp/${NAME}.wav"
done