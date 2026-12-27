#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace juce;

namespace
{
constexpr int FX_COUNT = 7;
constexpr int PARAM_COUNT = 5;
constexpr int STATE_MAGIC = 0x4B534954;
constexpr int STATE_VERSION = 2;

static String T (const char* s) { return String::fromUTF8 (s); }

static const char* fxNames[FX_COUNT] =
{
    "REVERSE", "THROW", "STUTTER", "TAPE", "DEMON", "DOUBLER", "PHONE"
};

static const char* fxDescriptions[FX_COUNT] =
{
    "TERS VOKAL DOKUSU", "TEMPO SENKRON EKO", "RITMIK VOKAL TEKRARI",
    "ANALOG BANT HAREKETI", "KARANLIK PITCH VE HARMONIK", "STEREO CIFT SES",
    "TELEFON / RADYO FILTRESI"
};

static const Colour fxColours[FX_COUNT] =
{
    Colour (0xffb78aff), Colour (0xff42d9ed), Colour (0xffffb454),
    Colour (0xff54e0ad), Colour (0xffff647c), Colour (0xfff28bd5),
    Colour (0xff8cbcff)
};

static const std::array<std::array<float, PARAM_COUNT>, FX_COUNT> defaultValues =
{{
    {{ 1.00f, 0.00f, 0.08f, 0.10f, 120.0f }},
    {{ 0.72f, 0.00f, 0.28f, 0.35f, 120.0f }},
    {{ 0.70f, 0.00f, 0.08f, 0.25f, 120.0f }},
    {{ 0.65f, 0.45f, 0.30f, 0.35f, 1.00f }},
    {{ 0.70f, -12.0f, 0.45f, 0.35f, 4.00f }},
    {{ 0.60f, 8.0f, 0.08f, 0.70f, 0.35f }},
    {{ 0.85f, 0.00f, 0.28f, 0.55f, 120.0f }}
}};

struct Region
{
    int start = 0;
    int end = 0;
    int effect = 0;
    std::array<float, PARAM_COUNT> p {{ 1.0f, 0.0f, 0.0f, 0.0f, 120.0f }};
    bool bypass = false;
};

struct EditState
{
    std::vector<Region> regions;
    std::array<std::array<float, PARAM_COUNT>, FX_COUNT> values = defaultValues;
    int activeEffect = 0;
    int selectionStart = 0;
    int selectionEnd = 0;
    int selectedLayer = -1;
};

static float readLinear (const float* data, int size, double position)
{
    if (size < 2 || position < 0.0 || position >= (double) size - 1.0)
        return 0.0f;
    const int i = (int) position;
    const float f = (float) (position - i);
    return data[i] + (data[i + 1] - data[i]) * f;
}

static float pitchRead (const float* data, int size, int index, double ratio, double window)
{
    window = jmax (128.0, window);
    const double phase = std::fmod ((double) index * std::abs (1.0 - ratio), window);
    float value = 0.0f, weightSum = 0.0f;
    for (int grain = 0; grain < 2; ++grain)
    {
        const double p = std::fmod (phase + grain * window * 0.5, window);
        const double delay = ratio < 1.0 ? p : window - p;
        const float weight = (float) std::sin (MathConstants<double>::pi * p / window);
        value += readLinear (data, size, index - delay) * weight;
        weightSum += weight;
    }
    return weightSum > 0.0001f ? value / weightSum : data[jlimit (0, size - 1, index)];
}

struct Biquad
{
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void setLowPass (double sampleRate, double frequency, double q = 0.707)
    {
        const double w = MathConstants<double>::twoPi * jlimit (20.0, sampleRate * 0.45, frequency) / sampleRate;
        const double c = std::cos (w), s = std::sin (w), alpha = s / (2.0 * q);
        const double a0 = 1.0 + alpha;
        b0 = ((1.0 - c) * 0.5) / a0; b1 = (1.0 - c) / a0; b2 = b0;
        a1 = (-2.0 * c) / a0; a2 = (1.0 - alpha) / a0;
        reset();
    }

    void setHighPass (double sampleRate, double frequency, double q = 0.707)
    {
        const double w = MathConstants<double>::twoPi * jlimit (20.0, sampleRate * 0.45, frequency) / sampleRate;
        const double c = std::cos (w), s = std::sin (w), alpha = s / (2.0 * q);
        const double a0 = 1.0 + alpha;
        b0 = ((1.0 + c) * 0.5) / a0; b1 = -(1.0 + c) / a0; b2 = b0;
        a1 = (-2.0 * c) / a0; a2 = (1.0 - alpha) / a0;
        reset();
    }

    void reset() { z1 = z2 = 0.0; }

    float process (float x)
    {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return (float) y;
    }
};

static float safeRms (const std::vector<float>& data)
{
    if (data.empty()) return 0.0f;
    double sum = 0.0;
    for (auto x : data) sum += (double) x * x;
    return (float) std::sqrt (sum / data.size() + 1.0e-12);
}

static float levelMatch (const std::vector<float>& dry, const std::vector<float>& wet)
{
    const float a = safeRms (dry), b = safeRms (wet);
    if (a < 1.0e-5f || b < 1.0e-5f) return 1.0f;
    return jlimit (0.5f, 2.0f, a / b);
}

static void processRegion (AudioBuffer<float>& buffer, const Region& region, double sampleRate)
{
    const int total = buffer.getNumSamples();
    const int start = region.start;
    const int end = region.end;
    const int length = end - start;
    if (region.bypass || length < 64 || start < 0 || end > total
        || sampleRate <= 0.0 || region.effect < 0 || region.effect >= FX_COUNT)
        return;

    const int channels = buffer.getNumChannels();
    const float amount = jlimit (0.0f, 1.0f, region.p[0]);
    const float pitch = region.p[1];
    const float drive = jlimit (0.0f, 1.0f, region.p[2]);
    const float tone = jlimit (0.0f, 1.0f, region.p[3]);
    const float rate = region.p[4];

    std::array<std::vector<float>, 2> dry;
    std::array<std::vector<float>, 2> wet;
    for (int ch = 0; ch < channels; ++ch)
    {
        const float* src = buffer.getReadPointer (ch) + start;
        dry[(size_t) ch].assign (src, src + length);
        wet[(size_t) ch] = dry[(size_t) ch];
    }

    const double semitoneRatio = std::pow (2.0, (double) pitch / 12.0);
    const int beatSamples = jmax (64, (int) std::round (sampleRate * 60.0 / jlimit (40.0, 240.0, (double) rate)));
    const int fadeSamples = jlimit (32, jmax (32, length / 3), (int) std::round (sampleRate * 0.006));

    for (int ch = 0; ch < channels; ++ch)
    {
        const auto& input = dry[(size_t) ch];
        auto& output = wet[(size_t) ch];
        const float* in = input.data();

        Biquad phoneHp1, phoneHp2, phoneLp1, phoneLp2, tapeLp;
        phoneHp1.setHighPass (sampleRate, 300.0 * std::pow (2.0, pitch / 12.0));
        phoneHp2.setHighPass (sampleRate, 300.0 * std::pow (2.0, pitch / 12.0));
        phoneLp1.setLowPass (sampleRate, 3400.0 * (0.75 + tone * 0.55));
        phoneLp2.setLowPass (sampleRate, 3400.0 * (0.75 + tone * 0.55));
        tapeLp.setLowPass (sampleRate, 12000.0 - tone * 6500.0);

        double phase = 0.0;
        const int divisions = amount < 0.25f ? 1 : amount < 0.50f ? 2 : amount < 0.78f ? 4 : 8;
        const int slice = jmax (96, beatSamples / divisions);

        for (int i = 0; i < length; ++i)
        {
            const float original = in[i];
            float processed = original;

            switch (region.effect)
            {
                case 0: // REVERSE
                {
                    const double speed = jlimit (0.5, 2.0, semitoneRatio);
                    const int reverseIndex = jlimit (0, length - 1, length - 1 - (int) std::round (i * speed));
                    processed = in[reverseIndex];
                    break;
                }

                case 1: // THROW: the selected audio remains intact; echoes are rendered after the selection.
                    processed = original;
                    break;

                case 2: // STUTTER: tempo-locked repeats, with a short crossfade at each slice boundary.
                {
                    const int beatStart = (i / beatSamples) * beatSamples;
                    const int inBeat = i - beatStart;
                    const int inSlice = inBeat % slice;
                    const int sourceOffset = jlimit (0, length - 1, beatStart + (int) std::floor (inSlice * jlimit (0.5, 2.0, semitoneRatio)));
                    float repeated = in[sourceOffset];
                    const int edge = jmin (jmax (12, (int) (sampleRate * 0.004)), slice / 3);
                    if (inSlice < edge && beatStart > 0)
                    {
                        const float blend = (float) inSlice / (float) jmax (1, edge);
                        const int tailIndex = jlimit (0, length - 1, beatStart - edge + inSlice);
                        repeated = in[tailIndex] * (1.0f - blend) + repeated * blend;
                    }
                    processed = original + amount * (repeated - original);
                    break;
                }

                case 3: // TAPE: amount controls modulation depth and the wet/dry blend.
                {
                    const double wowDepth = amount * (0.00035 + tone * 0.0028);
                    const double flutterDepth = amount * (0.00002 + drive * 0.00022);
                    const double wowRate = 0.25 + jlimit (0.1f, 8.0f, rate) * 0.22;
                    const double mod = std::sin (phase) * wowDepth
                                     + std::sin (phase * 13.7) * flutterDepth;
                    const double readPos = jlimit (0.0, (double) length - 1.001,
                                                   (double) i + mod * sampleRate);
                    const float modulated = readLinear (in, length, readPos);
                    const float filtered = tapeLp.process (modulated);
                    const float satDrive = 1.0f + drive * 5.0f + amount * 1.5f;
                    const float norm = std::tanh (satDrive);
                    const float saturated = norm > 0.0001f ? std::tanh (filtered * satDrive) / norm : filtered;
                    processed = original * (1.0f - amount) + saturated * amount;
                    phase += MathConstants<double>::twoPi * wowRate / sampleRate;
                    break;
                }

                case 4: // DEMON: pitched voice, sub layer and controlled harmonic edge.
                {
                    const float pitched = pitchRead (in, length, i, semitoneRatio, sampleRate * 0.075);
                    const float sub = pitchRead (in, length, i, 0.5, sampleRate * 0.095);
                    const float satDrive = 1.0f + drive * 9.0f + amount * 3.0f;
                    const float norm = std::tanh (satDrive);
                    const float saturated = std::tanh (pitched * satDrive) / jmax (0.001f, norm);
                    const float darkSub = sub * (0.18f + tone * 0.22f);
                    processed = original * (1.0f - amount)
                              + (pitched * 0.62f + saturated * (0.20f + drive * 0.12f) + darkSub) * amount;
                    break;
                }

                case 5: // DOUBLER: opposite-channel delayed voice creates stereo width.
                {
                    const int other = channels > 1 ? 1 - ch : ch;
                    const auto& otherInput = dry[(size_t) other];
                    const double delayMs = ch == 0 ? 0.019 : 0.027;
                    const double detune = std::pow (2.0, (pitch * 0.01) / 12.0);
                    const double wobble = std::sin (MathConstants<double>::twoPi * rate * i / sampleRate) * 0.0012;
                    const double readPos = (double) i - delayMs * sampleRate + wobble * sampleRate;
                    const float doubleVoice = readLinear (otherInput.data(), length, readPos * detune);
                    const float width = 0.20f + tone * 0.42f;
                    processed = original * (1.0f - amount * 0.42f)
                              + doubleVoice * amount * width;
                    if (drive > 0.001f)
                        processed = std::tanh (processed * (1.0f + drive * 1.5f)) / std::tanh (1.0f + drive * 1.5f);
                    break;
                }

                case 6: // PHONE: steep band-pass, presence and level-matched saturation.
                {
                    float band = phoneHp2.process (phoneHp1.process (original));
                    band = phoneLp2.process (phoneLp1.process (band));
                    const float satDrive = 1.0f + drive * 5.0f;
                    const float saturated = std::tanh (band * satDrive) / jmax (0.001f, std::tanh (satDrive));
                    const float presence = saturated + (saturated - phoneLp1.process (saturated)) * (0.12f + tone * 0.25f);
                    processed = original * (1.0f - amount) + presence * amount;
                    break;
                }

                default: break;
            }

            if (region.effect != 3 && region.effect != 4 && region.effect != 5 && region.effect != 6 && drive > 0.0001f)
            {
                const float d = 1.0f + drive * 3.0f;
                const float saturated = std::tanh (processed * d) / jmax (0.001f, std::tanh (d));
                processed = processed * (1.0f - drive * 0.35f) + saturated * drive * 0.35f;
            }

            if (region.effect == 0 || region.effect == 1 || region.effect == 2)
                processed += (processed - original) * tone * 0.12f;

            const float fadeIn = jmin (1.0f, (float) i / (float) fadeSamples);
            const float fadeOut = jmin (1.0f, (float) (length - 1 - i) / (float) fadeSamples);
            const float edge = jmin (fadeIn, fadeOut);
            output[(size_t) i] = original + edge * (processed - original);
        }
    }

    // Loudness compensation is applied only to the wet section and is bounded.
    if (region.effect == 4 || region.effect == 6)
    {
        for (int ch = 0; ch < channels; ++ch)
        {
            const float compensation = levelMatch (dry[(size_t) ch], wet[(size_t) ch]);
            for (auto& sample : wet[(size_t) ch]) sample *= compensation;
        }
    }

    for (int ch = 0; ch < channels; ++ch)
        buffer.copyFrom (ch, start, wet[(size_t) ch].data(), length);

    // THROW tail: repeat the final part of the selected phrase after the selection.
    if (region.effect == 1 && amount > 0.001f)
    {
        const int tailSourceLength = jmin (length, (int) (sampleRate * (0.12 + tone * 0.28)));
        const int echoGap = jmax (96, (int) std::round (beatSamples * 0.5));
        const int tailEnd = jmin (total, end + (int) (sampleRate * 2.0));
        const int tailSource = end - tailSourceLength;
        float gain = 0.62f * amount;
        for (int repeat = 0; repeat < 6; ++repeat)
        {
            const int echoStart = end + repeat * echoGap;
            if (echoStart >= tailEnd) break;
            const int count = jmin (tailSourceLength, tailEnd - echoStart);
            for (int ch = 0; ch < channels; ++ch)
            {
                float* dst = buffer.getWritePointer (ch);
                const float* src = buffer.getReadPointer (ch);
                Biquad lowPass;
                lowPass.setLowPass (sampleRate, 8500.0 - tone * 4200.0);
                for (int i = 0; i < count; ++i)
                {
                    const float fade = 1.0f - (float) i / (float) jmax (1, count);
                    const float echo = lowPass.process (src[tailSource + i]);
                    dst[echoStart + i] += echo * gain * fade;
                }
            }
            gain *= 0.52f;
        }
    }
}
} // namespace

struct KesitProcessor : AudioProcessor
{
    KesitProcessor()
        : AudioProcessor (BusesProperties().withInput ("Input", AudioChannelSet::stereo())
                                           .withOutput ("Output", AudioChannelSet::stereo()))
    {
        edit.values = defaultValues;
    }

    AudioBuffer<float> source, rendered, capture;
    EditState edit;
    std::vector<EditState> undoStack, redoStack;
    SpinLock audioLock, captureLock;
    double hostRate = 44100.0, sourceRate = 44100.0, playPosition = 0.0;
    std::atomic<bool> isRecording { false }, isPlaying { false };
    std::atomic<int> capturedSamples { 0 };

    void prepareToPlay (double rate, int) override
    {
        hostRate = rate;
        isRecording = false;
        const int capacity = jmax (rate > 0.0 ? (int) (rate * 600.0) : 44100 * 60, 44100);
        capture.setSize (2, capacity);
        capturedSamples = 0;
    }

    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& layout) const override
    {
        return layout.getMainInputChannelSet() == AudioChannelSet::stereo()
            && layout.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }

    void processBlock (AudioBuffer<float>& audio, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        const int count = audio.getNumSamples();

        if (isRecording.load())
        {
            const SpinLock::ScopedTryLockType captureGuard (captureLock);
            if (captureGuard.isLocked())
            {
                const int offset = capturedSamples.load();
                const int copyCount = jmin (count, capture.getNumSamples() - offset);
                if (copyCount > 0)
                {
                    for (int ch = 0; ch < 2; ++ch)
                        capture.copyFrom (ch, offset, audio, jmin (ch, audio.getNumChannels() - 1), 0, copyCount);
                    capturedSamples.store (offset + copyCount);
                }
                else isRecording.store (false);
            }
        }

        if (! isPlaying.load())
            return;

        const SpinLock::ScopedTryLockType lock (audioLock);
        if (! lock.isLocked())
            return;

        audio.clear();
        for (int i = 0; i < count; ++i, playPosition += sourceRate / jmax (1.0, hostRate))
        {
            if (playPosition >= rendered.getNumSamples() - 1)
            {
                isPlaying.store (false);
                break;
            }
            for (int ch = 0; ch < jmin (2, audio.getNumChannels()); ++ch)
                audio.setSample (ch, i, readLinear (rendered.getReadPointer (ch), rendered.getNumSamples(), playPosition));
        }
    }

    EditState snapshot() const { return edit; }

    void rememberUndo()
    {
        undoStack.push_back (snapshot());
        if (undoStack.size() > 50) undoStack.erase (undoStack.begin());
        redoStack.clear();
    }

    void restore (const EditState& state)
    {
        edit = state;
        edit.activeEffect = jlimit (0, FX_COUNT - 1, edit.activeEffect);
        edit.selectionStart = jlimit (0, source.getNumSamples(), edit.selectionStart);
        edit.selectionEnd = jlimit (edit.selectionStart, source.getNumSamples(), edit.selectionEnd);
        if (edit.selectedLayer >= (int) edit.regions.size()) edit.selectedLayer = (int) edit.regions.size() - 1;
        render();
    }

    void undo()
    {
        if (undoStack.empty()) return;
        redoStack.push_back (snapshot());
        const auto previous = undoStack.back();
        undoStack.pop_back();
        restore (previous);
    }

    void redo()
    {
        if (redoStack.empty()) return;
        undoStack.push_back (snapshot());
        const auto next = redoStack.back();
        redoStack.pop_back();
        restore (next);
    }

    void applyEffect()
    {
        if (source.getNumSamples() == 0 || edit.selectionEnd - edit.selectionStart < 64)
            return;
        rememberUndo();
        Region region;
        region.start = edit.selectionStart;
        region.end = edit.selectionEnd;
        region.effect = edit.activeEffect;
        region.p = edit.values[(size_t) edit.activeEffect];
        edit.regions.push_back (region);
        edit.selectedLayer = (int) edit.regions.size() - 1;
        render();
    }

    void toggleSelectedLayer()
    {
        if (edit.selectedLayer < 0 || edit.selectedLayer >= (int) edit.regions.size()) return;
        rememberUndo();
        edit.regions[(size_t) edit.selectedLayer].bypass = ! edit.regions[(size_t) edit.selectedLayer].bypass;
        render();
    }

    void removeSelectedLayer()
    {
        if (edit.selectedLayer < 0 || edit.selectedLayer >= (int) edit.regions.size()) return;
        rememberUndo();
        edit.regions.erase (edit.regions.begin() + edit.selectedLayer);
        edit.selectedLayer = edit.regions.empty() ? -1 : jmin (edit.selectedLayer, (int) edit.regions.size() - 1);
        render();
    }

    void clearLayers()
    {
        if (edit.regions.empty()) return;
        rememberUndo();
        edit.regions.clear();
        edit.selectedLayer = -1;
        render();
    }

    void render()
    {
        AudioBuffer<float> temp;
        temp.makeCopyOf (source);
        for (const auto& region : edit.regions)
            processRegion (temp, region, sourceRate);

        // Linked stereo peak safety: preserve stereo balance and only attenuate if the
        // complete render exceeds the safety ceiling. This is not advertised as a limiter.
        float peak = 0.0f;
        for (int ch = 0; ch < temp.getNumChannels(); ++ch)
            if (temp.getNumSamples() > 0)
                peak = jmax (peak, temp.getMagnitude (ch, 0, temp.getNumSamples()));
        if (peak > 0.985f)
        {
            const float gain = 0.985f / peak;
            temp.applyGain (gain);
        }

        const SpinLock::ScopedLockType lock (audioLock);
        std::swap (rendered, temp);
    }

    void setSource (AudioBuffer<float>&& audio, double rate)
    {
        isPlaying.store (false);
        source = std::move (audio);
        sourceRate = rate > 0.0 ? rate : 44100.0;
        edit.regions.clear();
        edit.selectionStart = edit.selectionEnd = 0;
        edit.selectedLayer = -1;
        undoStack.clear();
        redoStack.clear();
        render();
    }

    void getStateInformation (MemoryBlock& destData) override
    {
        MemoryOutputStream out (destData, false);
        out.writeInt (STATE_MAGIC);
        out.writeInt (STATE_VERSION);
        out.writeDouble (sourceRate);
        out.writeInt (source.getNumSamples());
        out.writeInt (source.getNumChannels());
        for (int ch = 0; ch < source.getNumChannels(); ++ch)
            for (int i = 0; i < source.getNumSamples(); ++i)
                out.writeFloat (source.getSample (ch, i));

        out.writeInt (edit.activeEffect);
        out.writeInt (edit.selectionStart);
        out.writeInt (edit.selectionEnd);
        out.writeInt (edit.selectedLayer);
        for (const auto& fx : edit.values)
            for (auto value : fx) out.writeFloat (value);

        out.writeInt ((int) edit.regions.size());
        for (const auto& r : edit.regions)
        {
            out.writeInt (r.start); out.writeInt (r.end); out.writeInt (r.effect);
            for (auto value : r.p) out.writeFloat (value);
            out.writeBool (r.bypass);
        }
    }

    void setStateInformation (const void* data, int size) override
    {
        if (data == nullptr || size < 24) return;
        MemoryInputStream in (data, (size_t) size, false);
        if (in.readInt() != STATE_MAGIC) return;
        const int version = in.readInt();
        if (version < 1 || version > STATE_VERSION) return;
        const double rate = in.readDouble();
        const int samples = in.readInt();
        const int channels = in.readInt();
        if (samples < 0 || samples > 44100 * 60 * 10 || channels < 1 || channels > 2) return;

        AudioBuffer<float> restored (channels, samples);
        for (int ch = 0; ch < channels; ++ch)
            for (int i = 0; i < samples; ++i)
                restored.setSample (ch, i, in.readFloat());

        EditState next;
        next.values = defaultValues;
        next.activeEffect = jlimit (0, FX_COUNT - 1, in.readInt());
        next.selectionStart = in.readInt();
        next.selectionEnd = in.readInt();
        next.selectedLayer = in.readInt();
        for (auto& fx : next.values)
            for (auto& value : fx) value = in.readFloat();

        const int regionCount = jlimit (0, 10000, in.readInt());
        next.regions.reserve ((size_t) regionCount);
        for (int i = 0; i < regionCount; ++i)
        {
            Region r;
            r.start = in.readInt(); r.end = in.readInt(); r.effect = in.readInt();
            for (auto& value : r.p) value = in.readFloat();
            r.bypass = in.readBool();
            if (r.start >= 0 && r.end > r.start && r.end <= samples && r.effect >= 0 && r.effect < FX_COUNT)
                next.regions.push_back (r);
        }

        source = std::move (restored);
        sourceRate = rate > 0.0 ? rate : 44100.0;
        edit = std::move (next);
        edit.selectionStart = jlimit (0, samples, edit.selectionStart);
        edit.selectionEnd = jlimit (edit.selectionStart, samples, edit.selectionEnd);
        edit.selectedLayer = edit.regions.empty() ? -1 : jlimit (-1, (int) edit.regions.size() - 1, edit.selectedLayer);
        undoStack.clear(); redoStack.clear();
        render();
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "KESIT"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
};

struct KesitLookAndFeel : LookAndFeel_V4
{
    Colour accent = fxColours[0];
    Typeface::Ptr displayTypeface, uiTypeface, uiBoldTypeface;

    KesitLookAndFeel()
    {
        int displaySize = 0, regularSize = 0, boldSize = 0;
        if (auto* data = BinaryData::getNamedResource ("Oxanium.ttf", displaySize))
            displayTypeface = Typeface::createSystemTypefaceFor (data, displaySize);
        if (auto* data = BinaryData::getNamedResource ("Rajdhani-Regular.ttf", regularSize))
            uiTypeface = Typeface::createSystemTypefaceFor (data, regularSize);
        if (auto* data = BinaryData::getNamedResource ("Rajdhani-SemiBold.ttf", boldSize))
            uiBoldTypeface = Typeface::createSystemTypefaceFor (data, boldSize);
    }

    Font displayFont (float size) const
    {
        return displayTypeface != nullptr ? Font (FontOptions (size).withTypeface (displayTypeface))
                                          : Font (FontOptions (size).withName ("Arial").withStyle ("Bold"));
    }

    void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float position,
                           float startAngle, float endAngle, Slider&) override
    {
        const float d = (float) jmin (w, h) - 24.0f;
        const float radius = d * 0.5f, cx = x + w * 0.5f, cy = y + h * 0.5f;
        const float angle = startAngle + position * (endAngle - startAngle);

        g.setColour (Colour (0x55000000));
        g.fillEllipse (cx - radius + 2.0f, cy - radius + 5.0f, d, d);
        g.setGradientFill (ColourGradient (Colour (0xff202a3b), cx, cy - radius,
                                            Colour (0xff080d16), cx, cy + radius, false));
        g.fillEllipse (cx - radius, cy - radius, d, d);
        g.setColour (Colour (0xff344158));
        g.drawEllipse (cx - radius + 1.0f, cy - radius + 1.0f, d - 2.0f, d - 2.0f, 1.2f);

        Path track;
        track.addCentredArc (cx, cy, radius - 6.0f, radius - 6.0f, 0.0f, startAngle, endAngle, true);
        g.setColour (Colour (0xff303c51));
        g.strokePath (track, PathStrokeType (5.0f, PathStrokeType::curved, PathStrokeType::rounded));

        Path active;
        active.addCentredArc (cx, cy, radius - 6.0f, radius - 6.0f, 0.0f, startAngle, angle, true);
        g.setColour (accent.withAlpha (0.18f));
        g.strokePath (active, PathStrokeType (9.0f, PathStrokeType::curved, PathStrokeType::rounded));
        g.setColour (accent);
        g.strokePath (active, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));

        const float px = cx + std::sin (angle) * radius * 0.62f;
        const float py = cy - std::cos (angle) * radius * 0.62f;
        g.setColour (accent.withAlpha (0.22f));
        g.drawLine (cx, cy, px, py, 6.0f);
        g.setColour (Colours::white.withAlpha (0.95f));
        g.drawLine (cx, cy, px, py, 2.0f);
        g.setColour (accent);
        g.fillEllipse (cx - 3.5f, cy - 3.5f, 7.0f, 7.0f);
    }

    void drawButtonBackground (Graphics& g, Button& b, const Colour&, bool hover, bool down) override
    {
        auto r = b.getLocalBounds().toFloat().reduced (1.0f);
        const bool active = b.getToggleState();
        Colour fill = active ? accent.withAlpha (0.18f) : Colour (0xff111a29);
        if (hover) fill = fill.brighter (0.08f);
        if (down) fill = fill.brighter (0.16f);
        g.setGradientFill (ColourGradient (fill.brighter (0.035f), r.getX(), r.getY(),
                                           fill.darker (0.08f), r.getX(), r.getBottom(), false));
        g.fillRoundedRectangle (r, 10.0f);
        g.setColour (active ? accent : Colour (0xff2b394f));
        g.drawRoundedRectangle (r, 10.0f, active ? 1.6f : 1.0f);
    }


    void drawButtonText (Graphics& g, TextButton& button, bool shouldDrawButtonAsHighlighted,
                         bool shouldDrawButtonAsDown) override
    {
        auto bounds = button.getLocalBounds().toFloat().reduced (7.0f, 3.0f);
        g.setColour (button.isEnabled() ? Colours::white : Colour (0xff667386));
        g.setFont (uiFont (button.getButtonText().contains ("\\n") ? 13.0f : 12.0f, true));
        g.drawFittedText (button.getButtonText(), bounds.toNearestInt(), Justification::centred, 2,
                          0.88f);
    }

    Font uiFont (float size, bool bold = false) const
    {
        const auto face = bold ? uiBoldTypeface : uiTypeface;
        return face != nullptr ? Font (FontOptions (size).withTypeface (face))
                               : Font (FontOptions (size).withName ("Arial").withStyle (bold ? "Bold" : "Regular"));
    }
};

struct KesitEditor : AudioProcessorEditor, DragAndDropContainer, Timer
{
    KesitProcessor& processor;
    KesitLookAndFeel look;

    TextButton record { "REC (KAYIT)" }, open { "OPEN (DOSYA AÇ)" }, preview { "PREVIEW (DİNLE)" },
        apply { "APPLY (UYGULA)" }, undo { "UNDO (GERİ AL)" }, redo { "REDO (YİNELE)" },
        bypass { "BYPASS (KAPAT)" }, remove { "DELETE (SİL)" }, exportWav { "EXPORT WAV (DIŞA AKTAR)" },
        dragToDaw { "TO DAW (DAW'A)" }, clearAll { "CLEAR (TEMİZLE)" };

    TextButton effects[FX_COUNT];
    Slider knobs[PARAM_COUNT];
    Label labels[PARAM_COUNT];
    Label status;
    std::unique_ptr<FileChooser> chooser;
    Rectangle<int> waveform { 24, 112, 1052, 270 };
    bool draggingSelection = false;
    float rgbPhase = 0.0f;
    int splashFrames = 108;
    float splashProgress = 0.0f;

    const char* paramLabels[FX_COUNT][PARAM_COUNT] =
    {
        { "MIX (KARIŞIM)", "SPEED (HIZ)", "DRIVE", "TONE (TON)", "BPM" },
        { "AMOUNT (MİKTAR)", "PITCH", "FEEDBACK (GERİ BESLEME)", "TONE (TON)", "BPM" },
        { "INTENSITY (YOĞUNLUK)", "PITCH", "DRIVE", "GATE", "BPM" },
        { "AMOUNT (MİKTAR)", "WOW", "SATURATION (DOYGUNLUK)", "TONE (TON)", "RATE (HIZ)" },
        { "AMOUNT (MİKTAR)", "PITCH", "DRIVE", "FORMANT", "RATE (HIZ)" },
        { "AMOUNT (MİKTAR)", "DETUNE (AKORT)", "DRIVE", "WIDTH (GENİŞLİK)", "RATE (HIZ)" },
        { "AMOUNT (MİKTAR)", "CENTER (MERKEZ)", "DRIVE", "BANDWIDTH (BANT)", "BPM" }
    };

    KesitEditor (KesitProcessor& p) : AudioProcessorEditor (p), processor (p)
    {
        setLookAndFeel (&look);
        setResizable (true, true);
        setResizeLimits (980, 720, 1800, 1300);
        setSize (1180, 860);
        startTimerHz (30);

        for (int fx = 0; fx < FX_COUNT; ++fx)
        {
            effects[fx].setButtonText (String (fxNames[fx]) + "\\n" + String (fxDescriptions[fx]));
            effects[fx].setLookAndFeel (&look);
            effects[fx].setColour (TextButton::textColourOffId, Colours::white);
            effects[fx].setColour (TextButton::textColourOnId, Colours::white);
            effects[fx].setTooltip (fxDescriptions[fx]);
            addAndMakeVisible (effects[fx]);
            effects[fx].onClick = [this, fx]
            {
                processor.edit.activeEffect = fx;
                look.accent = fxColours[fx];
                syncControls();
                repaint();
            };
        }

        for (int k = 0; k < PARAM_COUNT; ++k)
        {
            knobs[k].setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            knobs[k].setTextBoxStyle (Slider::TextBoxBelow, false, 82, 22);
            knobs[k].setLookAndFeel (&look);
            knobs[k].setColour (Slider::textBoxTextColourId, Colour (0xffe8eef8));
            knobs[k].setColour (Slider::textBoxBackgroundColourId, Colour (0xff0a111d));
            knobs[k].setColour (Slider::textBoxOutlineColourId, Colour (0xff34435c));
            knobs[k].setColour (Slider::thumbColourId, fxColours[0]);
            knobs[k].setColour (Slider::rotarySliderFillColourId, fxColours[0]);
            labels[k].setJustificationType (Justification::centred);
            labels[k].setColour (Label::textColourId, Colour (0xff9baac0));
            labels[k].setFont (look.uiFont (11.0f, true));
            addAndMakeVisible (knobs[k]);
            addAndMakeVisible (labels[k]);
            knobs[k].onDragStart = [this]
            {
                processor.rememberUndo();
            };
            knobs[k].onValueChange = [this, k]
            {
                processor.edit.values[(size_t) processor.edit.activeEffect][(size_t) k] = (float) knobs[k].getValue();
                repaint();
            };
        }

        for (auto* b : { &record, &open, &preview, &apply, &undo, &redo, &bypass, &remove, &exportWav, &dragToDaw, &clearAll })
        {
            b->setLookAndFeel (&look);
            b->setColour (TextButton::textColourOffId, Colours::white);
            b->setColour (TextButton::textColourOnId, Colours::white);
            addAndMakeVisible (*b);
        }

        status.setColour (Label::textColourId, Colour (0xff8f9db2));
        status.setFont (look.uiFont (10.5f, true));
        status.setJustificationType (Justification::centredLeft);
        addAndMakeVisible (status);

        record.onClick = [this] { toggleRecord(); };
        open.onClick = [this] { openAudio(); };
        preview.onClick = [this] { togglePreview(); };
        apply.onClick = [this]
        {
            processor.applyEffect();
            status.setText (processor.edit.regions.empty() ? "Select a region (Bölge seç), then Apply (Uygula)." : "Effect applied (Efekt uygulandı). Undo ready (Geri al hazır).", dontSendNotification);
            syncControls();
            repaint();
        };
        undo.onClick = [this] { processor.undo(); syncControls(); repaint(); };
        redo.onClick = [this] { processor.redo(); syncControls(); repaint(); };
        bypass.onClick = [this] { processor.toggleSelectedLayer(); syncControls(); repaint(); };
        remove.onClick = [this] { processor.removeSelectedLayer(); syncControls(); repaint(); };
        clearAll.onClick = [this] { processor.clearLayers(); syncControls(); repaint(); };
        exportWav.onClick = [this] { exportAudio(); };
        dragToDaw.addMouseListener (this, false);

        syncControls();
    }

    ~KesitEditor() override
    {
        stopTimer();
        dragToDaw.removeMouseListener (this);
        for (auto& b : effects) b.setLookAndFeel (nullptr);
        for (auto& k : knobs) k.setLookAndFeel (nullptr);
        for (auto* b : { &record, &open, &preview, &apply, &undo, &redo, &bypass, &remove, &exportWav, &dragToDaw, &clearAll })
            b->setLookAndFeel (nullptr);
        setLookAndFeel (nullptr);
    }

    void timerCallback() override
    {
        rgbPhase += 0.0065f;
        if (rgbPhase >= 1.0f) rgbPhase -= 1.0f;
        if (splashFrames > 0)
        {
            --splashFrames;
            splashProgress = 1.0f - (float) splashFrames / 108.0f;
        }
        repaint();
    }

    void syncControls()
    {
        const int fx = jlimit (0, FX_COUNT - 1, processor.edit.activeEffect);
        look.accent = fxColours[fx];
        for (int i = 0; i < FX_COUNT; ++i)
        {
            effects[i].setToggleState (i == fx, dontSendNotification);
            effects[i].setColour (TextButton::textColourOffId, i == fx ? fxColours[i] : Colours::white);
        }

        for (int k = 0; k < PARAM_COUNT; ++k)
        {
            labels[k].setText (paramLabels[fx][k], dontSendNotification);
            double min = 0.0, max = 1.0, step = 0.01;
            if (k == 1)
            {
                if (fx == 0) { min = -12.0; max = 12.0; step = 0.1; }
                else if (fx == 1 || fx == 2 || fx == 4) { min = -12.0; max = 12.0; step = 0.1; }
                else if (fx == 3) { min = 0.1; max = 8.0; step = 0.01; }
                else if (fx == 5) { min = -20.0; max = 20.0; step = 0.1; }
                else { min = -12.0; max = 12.0; step = 0.1; }
            }
            if (k == 4)
            {
                if (fx == 1 || fx == 2 || fx == 6) { min = 40.0; max = 240.0; step = 1.0; }
                else if (fx == 3 || fx == 4 || fx == 5) { min = 0.1; max = 8.0; step = 0.01; }
                else { min = 40.0; max = 240.0; step = 1.0; }
            }
            knobs[k].setRange (min, max, step);
            const float value = processor.edit.values[(size_t) fx][(size_t) k];
            knobs[k].setValue (jlimit (min, max, (double) value), dontSendNotification);
            knobs[k].setColour (Slider::thumbColourId, fxColours[fx]);
            knobs[k].setColour (Slider::rotarySliderFillColourId, fxColours[fx]);
            knobs[k].setTextValueSuffix (k == 1 ? (fx == 5 ? " ct" : " st") : (k == 4 ? (fx == 1 || fx == 2 || fx == 6 ? " BPM" : " Hz") : ""));
        }

        const bool hasSelection = processor.edit.selectionEnd - processor.edit.selectionStart >= 64;
        apply.setEnabled (hasSelection);
        const bool hasLayer = processor.edit.selectedLayer >= 0 && processor.edit.selectedLayer < (int) processor.edit.regions.size();
        bypass.setEnabled (hasLayer);
        remove.setEnabled (hasLayer);
        undo.setEnabled (! processor.undoStack.empty());
        redo.setEnabled (! processor.redoStack.empty());
        clearAll.setEnabled (! processor.edit.regions.empty());
        status.setText (hasSelection ? "BÖLGE SEÇİLDİ  /  UYGULAMAYA HAZIR" : "BÖLGE SEÇMEK İÇİN DALGA FORMUNDA SÜRÜKLE", dontSendNotification);
    }

    void toggleRecord()
    {
        if (! processor.isRecording.load())
        {
            processor.isPlaying.store (false);
            processor.capturedSamples.store (0);
            processor.isRecording.store (true);
            record.setButtonText ("■  STOP (DURDUR)");
            status.setText ("RECORDING FROM DAW (DAW'DAN KAYIT)...", dontSendNotification);
            return;
        }

        processor.isRecording.store (false);
        const SpinLock::ScopedLockType lock (processor.captureLock);
        const int count = processor.capturedSamples.load();
        record.setButtonText ("REC (KAYIT)");
        if (count < 64) return;
        AudioBuffer<float> audio (2, count);
        for (int ch = 0; ch < 2; ++ch)
            audio.copyFrom (ch, 0, processor.capture, ch, 0, count);
        processor.setSource (std::move (audio), processor.hostRate);
        syncControls();
        repaint();
    }

    void openAudio()
    {
        chooser = std::make_unique<FileChooser> ("Open audio file", File(), "*.wav;*.aif;*.aiff;*.flac");
        chooser->launchAsync (FileBrowserComponent::openMode | FileBrowserComponent::canSelectFiles,
            [this] (const FileChooser& fc)
            {
                const auto file = fc.getResult();
                if (file == File()) return;
                AudioFormatManager manager;
                manager.registerBasicFormats();
                std::unique_ptr<AudioFormatReader> reader (manager.createReaderFor (file));
                if (reader == nullptr || reader->lengthInSamples < 1 || reader->lengthInSamples > reader->sampleRate * 600.0)
                {
                    status.setText ("Could not open audio (Ses açılamadı, max 10 min).", dontSendNotification);
                    return;
                }

                const int samples = (int) reader->lengthInSamples;
                AudioBuffer<float> decoded (jmax (1, (int) reader->numChannels), samples);
                reader->read (&decoded, 0, samples, 0, true, reader->numChannels > 1);
                AudioBuffer<float> stereo (2, samples);
                stereo.copyFrom (0, 0, decoded, 0, 0, samples);
                stereo.copyFrom (1, 0, decoded, reader->numChannels > 1 ? 1 : 0, 0, samples);
                processor.setSource (std::move (stereo), reader->sampleRate);
                syncControls();
                repaint();
            });
    }

    void togglePreview()
    {
        if (processor.isPlaying.load())
        {
            processor.isPlaying.store (false);
            preview.setButtonText ("PREVIEW (DİNLE)");
            return;
        }
        if (processor.rendered.getNumSamples() == 0) return;
        {
            const SpinLock::ScopedLockType lock (processor.audioLock);
            processor.playPosition = 0.0;
        }
        processor.isPlaying.store (true);
        preview.setButtonText ("STOP PREVIEW (DİNLEMEYİ DURDUR)");
    }

    bool writeWav (const File& file)
    {
        AudioBuffer<float> copy;
        {
            const SpinLock::ScopedLockType lock (processor.audioLock);
            if (processor.rendered.getNumSamples() == 0) return false;
            copy.makeCopyOf (processor.rendered);
        }
        file.deleteFile();
        std::unique_ptr<FileOutputStream> stream (file.createOutputStream());
        if (stream == nullptr) return false;
        WavAudioFormat wav;
        std::unique_ptr<AudioFormatWriter> writer (wav.createWriterFor (stream.get(), processor.sourceRate, 2, 24, {}, 0));
        if (writer == nullptr) return false;
        stream.release();
        return writer->writeFromAudioSampleBuffer (copy, 0, copy.getNumSamples());
    }

    void exportAudio()
    {
        chooser = std::make_unique<FileChooser> ("Export processed WAV (İşlenmiş WAV'ı dışa aktar)",
            File::getSpecialLocation (File::userMusicDirectory).getChildFile ("Kesit.wav"), "*.wav");
        chooser->launchAsync (FileBrowserComponent::saveMode | FileBrowserComponent::warnAboutOverwriting,
            [this] (const FileChooser& fc)
            {
                if (fc.getResult() == File()) return;
                const bool ok = writeWav (fc.getResult().withFileExtension ("wav"));
                status.setText (ok ? "WAV EXPORTED (DIŞA AKTARILDI)." : "WAV EXPORT FAILED (DIŞA AKTARMA HATASI).", dontSendNotification);
            });
    }

    int sampleAt (int x) const
    {
        const int count = processor.source.getNumSamples();
        if (count <= 0 || waveform.getWidth() <= 0) return 0;
        const int local = jlimit (0, waveform.getWidth(), x - waveform.getX());
        return (int) ((double) local / waveform.getWidth() * count);
    }

    void mouseDown (const MouseEvent& e) override
    {
        if (e.eventComponent == this && waveform.contains (e.getPosition()))
        {
            draggingSelection = true;
            const int at = sampleAt (e.x);
            processor.edit.selectionStart = processor.edit.selectionEnd = at;
            processor.edit.selectedLayer = -1;
            syncControls();
            repaint();
        }
    }

    void mouseDrag (const MouseEvent& e) override
    {
        if (e.eventComponent == &dragToDaw)
        {
            if (isDragAndDropActive() || e.getDistanceFromDragStart() < 6) return;
            auto folder = File::getSpecialLocation (File::userMusicDirectory).getChildFile ("Kesit");
            folder.createDirectory();
            const auto file = folder.getNonexistentChildFile ("kesit", ".wav");
            if (writeWav (file))
                DragAndDropContainer::performExternalDragDropOfFiles ({ file.getFullPathName() }, false, this);
        }
        else if (draggingSelection && waveform.contains (e.getMouseDownPosition()))
        {
            const int a = sampleAt (e.getMouseDownX()), b = sampleAt (e.x);
            processor.edit.selectionStart = jmin (a, b);
            processor.edit.selectionEnd = jmax (a, b);
            syncControls();
            repaint();
        }
    }

    void mouseUp (const MouseEvent& e) override
    {
        if (e.eventComponent == this) draggingSelection = false;
    }

    void drawPanel (Graphics& g, Rectangle<float> r, float radius = 16.0f)
    {
        g.setColour (Colour (0x55000000));
        g.fillRoundedRectangle (r.translated (0.0f, 4.0f), radius);
        g.setGradientFill (ColourGradient (Colour (0xff151f30), r.getX(), r.getY(),
                                            Colour (0xff0b121e), r.getX(), r.getBottom(), false));
        g.fillRoundedRectangle (r, radius);
        g.setColour (Colour (0xff27364c));
        g.drawRoundedRectangle (r, radius, 1.0f);
    }

    void paint (Graphics& g) override
    {
        const float sx = (float) getWidth() / 1100.0f;
        const float sy = (float) getHeight() / 800.0f;
        g.fillAll (Colour (0xff070b12));
        g.addTransform (AffineTransform::scale (sx, sy));

        g.setGradientFill (ColourGradient (Colour (0xff111a29), 0.0f, 0.0f,
                                            Colour (0xff060a11), 1100.0f, 800.0f, false));
        g.fillRect (0, 0, 1100, 800);

        // Subtle background geometry.
        g.setColour (Colour (0x0d8cbcff));
        for (int x = 0; x < 1100; x += 44) g.drawVerticalLine (x, 0.0f, 800.0f);
        for (int y = 0; y < 800; y += 44) g.drawHorizontalLine (y, 0.0f, 1100.0f);

        drawPanel (g, Rectangle<float> (20, 16, 1060, 78), 17.0f);
        g.setColour (look.accent.withAlpha (0.18f));
        g.fillRoundedRectangle (20, 16, 5, 78, 2.5f);
        g.setColour (look.accent.withAlpha (0.12f));
        g.fillEllipse (32, 28, 48, 48);
        g.setColour (look.accent);
        g.drawEllipse (32, 28, 48, 48, 1.2f);
        g.setColour (Colours::white);
        g.setFont (look.displayFont (31.0f));
        g.drawText ("K", 32, 31, 48, 42, Justification::centred);
        g.setFont (look.displayFont (31.0f));
        g.drawText ("KESIT", 92, 22, 210, 42, Justification::centredLeft);
        g.setColour (Colour (0xff9aa9bf));
        g.setFont (look.uiFont (12.0f, true));
        g.drawText ("VOCAL FX WORKSTATION     •     VST3", 96, 64, 360, 18, Justification::centredLeft);

        g.setColour (look.accent);
        g.fillEllipse (410, 48, 7, 7);
        g.setColour (Colour (0xffa8b5c8));
        g.setFont (look.uiFont (12.0f, true));
        g.drawText (processor.source.getNumSamples() > 0 ? "AUDIO READY (SES HAZIR)" : "WAITING FOR AUDIO (SES BEKLENİYOR)",
                    424, 42, 150, 18, Justification::centredLeft);

        float peak = 0.0f;
        if (processor.rendered.getNumSamples() > 0)
            for (int ch = 0; ch < processor.rendered.getNumChannels(); ++ch)
                peak = jmax (peak, processor.rendered.getMagnitude (ch, 0, processor.rendered.getNumSamples()));
        const float peakDb = Decibels::gainToDecibels (peak, -100.0f);
        g.setColour (peak > 0.985f ? Colour (0xffffb454) : Colour (0xffb9c5d7));
        g.setFont (look.uiFont (13.0f, true));
        g.drawText ("OUTPUT  (CIKIS)  " + String (peakDb, 1) + " dBFS", 590, 42, 145, 18, Justification::centredLeft);

        // Waveform display.
        const Rectangle<float> wave (24, 112, 1052, 270);
        drawPanel (g, wave, 16.0f);
        g.setColour (Colour (0xff8190a8));
        g.setFont (look.uiFont (12.0f, true));
        g.drawText ("WAVEFORM (DALGA FORMU)  /  SELECT REGION (BOLGE SEC)", 42, 124, 330, 18, Justification::centredLeft);
        g.setColour (Colour (0xff33445d));
        g.drawHorizontalLine (247, 42.0f, 1058.0f);
        g.drawVerticalLine (550, 151.0f, 352.0f);

        const int count = processor.rendered.getNumSamples();
        if (count <= 0)
        {
            g.setColour (Colour (0xff8b9ab0));
            g.setFont (look.uiFont (17.0f, true));
            g.drawText ("DROP VOCAL (VOKALİ BIRAK)  /  OPEN AUDIO (DOSYA AÇ)  /  RECORD (KAYDET)",
                        wave.reduced (20.0f).toNearestInt(), Justification::centred);
        }
        else
        {
            const float laneTop[2] = { 155.0f, 253.0f };
            const float laneHeight = 84.0f;
            for (int ch = 0; ch < jmin (2, processor.rendered.getNumChannels()); ++ch)
            {
                const float* data = processor.rendered.getReadPointer (ch);
                for (int x = 0; x < 1012; ++x)
                {
                    const int a = (int) ((int64) x * count / 1012);
                    const int b = jmax (a + 1, (int) ((int64) (x + 1) * count / 1012));
                    float lo = 1.0f, hi = -1.0f;
                    for (int i = a; i < jmin (b, count); ++i)
                    {
                        lo = jmin (lo, data[i]);
                        hi = jmax (hi, data[i]);
                    }
                    const float center = laneTop[ch] + laneHeight * 0.5f;
                    const float top = center - hi * laneHeight * 0.46f;
                    const float bottom = center - lo * laneHeight * 0.46f;
                    g.setColour (look.accent.withAlpha (ch == 0 ? 0.92f : 0.55f));
                    g.drawLine (42.0f + x, top, 42.0f + x, jmax (top + 1.0f, bottom), 1.0f);
                }
            }

            if (processor.edit.selectionEnd > processor.edit.selectionStart)
            {
                const float x1 = 42.0f + (float) processor.edit.selectionStart / count * 1012.0f;
                const float x2 = 42.0f + (float) processor.edit.selectionEnd / count * 1012.0f;
                g.setColour (look.accent.withAlpha (0.16f));
                g.fillRect (x1, 151.0f, x2 - x1, 201.0f);
                g.setColour (look.accent);
                g.drawLine (x1, 151.0f, x1, 352.0f, 1.5f);
                g.drawLine (x2, 151.0f, x2, 352.0f, 1.5f);
                g.fillRoundedRectangle (x1 - 3.0f, 151.0f, 6.0f, 10.0f, 2.0f);
                g.fillRoundedRectangle (x2 - 3.0f, 151.0f, 6.0f, 10.0f, 2.0f);
            }
        }

        // Applied layer strip.
        g.setColour (Colour (0xff9aa9bf));
        g.setFont (look.uiFont (11.0f, true));
        g.drawText ("LAYERS (KATMANLAR)", 42, 356, 62, 14, Justification::centredLeft);
        int layerX = 110;
        for (int i = 0; i < (int) processor.edit.regions.size() && i < 12; ++i)
        {
            const auto& layer = processor.edit.regions[(size_t) i];
            const Colour c = fxColours[layer.effect].withAlpha (layer.bypass ? 0.35f : 1.0f);
            g.setColour (c.withAlpha (0.15f));
            g.fillRoundedRectangle ((float) layerX, 354.0f, 92.0f, 19.0f, 5.0f);
            g.setColour (i == processor.edit.selectedLayer ? c : Colour (0xff708098));
            g.drawRoundedRectangle ((float) layerX, 354.0f, 92.0f, 19.0f, 5.0f, 1.0f);
            g.setFont (look.uiFont (10.0f, true));
            g.drawText (String (i + 1) + "  " + fxNames[layer.effect] + (layer.bypass ? "  OFF" : ""),
                        layerX + 4, 355, 84, 16, Justification::centred);
            layerX += 98;
        }

        // Effect selector.
        g.setColour (Colour (0xffaab7ca));
        g.setFont (look.uiFont (12.0f, true));
        g.drawText ("01  /  FX ENGINE (EFEKT MOTORU)", 26, 397, 250, 18, Justification::centredLeft);
        g.setColour (look.accent);
        g.drawText (fxDescriptions[processor.edit.activeEffect], 670, 397, 386, 18, Justification::centredRight);

        // Parameter panel.
        drawPanel (g, Rectangle<float> (20, 472, 1060, 218), 17.0f);
        g.setColour (Colour (0xffaab7ca));
        g.setFont (look.uiFont (12.0f, true));
        g.drawText ("02  /  SOUND DESIGN (SES TASARIMI)", 40, 486, 240, 18, Justification::centredLeft);
        g.setColour (look.accent.withAlpha (0.75f));
        g.fillRoundedRectangle (40, 510, 38, 3, 1.5f);
        g.setColour (Colour (0xff74839a));
        g.setFont (look.uiFont (11.0f, false));
        g.drawText ("PRECISION CONTROLS (HASSAS KONTROLLER)", 755, 486, 300, 18, Justification::centredRight);


        // Animated RGB perimeter, layered to create a restrained neon glow.
        {
            const auto frame = Rectangle<float> (5.0f, 5.0f, 1090.0f, 790.0f);
            Path rim;
            rim.addRoundedRectangle (frame, 22.0f);
            const float hue = rgbPhase;
            ColourGradient rgb (Colour::fromHSV (hue, 0.88f, 1.0f, 1.0f), 5.0f, 0.0f,
                                Colour::fromHSV (std::fmod (hue + 0.34f, 1.0f), 0.88f, 1.0f, 1.0f),
                                1095.0f, 0.0f, false);
            rgb.addColour (0.50, Colour::fromHSV (std::fmod (hue + 0.67f, 1.0f), 0.88f, 1.0f, 1.0f));
            rgb.addColour (0.78, Colour::fromHSV (std::fmod (hue + 0.84f, 1.0f), 0.88f, 1.0f, 1.0f));
            g.setGradientFill (rgb);
            g.strokePath (rim, PathStrokeType (8.0f, PathStrokeType::curved, PathStrokeType::rounded));
            g.setGradientFill (rgb);
            g.strokePath (rim, PathStrokeType (2.0f, PathStrokeType::curved, PathStrokeType::rounded));
        }

        // Branded welcome / loading transition. Main workstation appears after the intro.
        if (splashFrames > 0)
        {
            const float alpha = jmin (1.0f, (float) splashFrames / 18.0f);
            g.setColour (Colour (0xff03050b).withAlpha (0.985f));
            g.fillRect (0, 0, 1100, 800);

            ColourGradient aura (look.accent.withAlpha (0.20f), 550.0f, 320.0f,
                                 Colour (0xff03050b).withAlpha (0.0f), 550.0f, 760.0f, true);
            g.setGradientFill (aura);
            g.fillEllipse (190, 70, 720, 650);

            const float ringPulse = 1.0f + 0.035f * std::sin (rgbPhase * MathConstants<float>::twoPi);
            g.setColour (look.accent.withAlpha (0.14f));
            g.drawEllipse (410, 205, 280, 280, 14.0f);
            g.setColour (look.accent.withAlpha (0.65f));
            g.drawEllipse (430, 225, 240, 240, 2.0f);
            g.setColour (look.accent.withAlpha (0.20f));
            g.drawEllipse (450, 245, 200 * ringPulse, 200 * ringPulse, 1.0f);

            g.setColour (Colours::white);
            g.setFont (look.displayFont (66.0f));
            g.drawText ("KESIT", 300, 285, 500, 88, Justification::centred);

            g.setColour (look.accent);
            g.setFont (look.uiFont (22.0f, true));
            g.drawText ("WELCOME TO KESIT", 300, 390, 500, 32, Justification::centred);
            g.setColour (Colour (0xffaab6c9));
            g.setFont (look.uiFont (15.0f, true));
            g.drawText ("VOCAL FX WORKSTATION  /  VOKAL EFEKT ISTASYONU", 260, 430, 580, 26, Justification::centred);

            g.setColour (Colour (0xff74839b));
            g.setFont (look.uiFont (12.0f, true));
            g.drawText ("INITIALIZING AUDIO ENGINE  (SES MOTORU HAZIRLANIYOR)", 250, 500, 600, 22, Justification::centred);

            const Rectangle<float> track (400, 542, 300, 5);
            g.setColour (Colour (0xff182337));
            g.fillRoundedRectangle (track, 2.5f);
            g.setColour (look.accent);
            g.fillRoundedRectangle (track.withWidth (track.getWidth() * splashProgress), 2.5f);
            g.setColour (Colour (0xff6e7d92));
            g.setFont (look.uiFont (10.0f, false));
            g.drawText ("LOADING  " + String ((int) (splashProgress * 100.0f)) + "%", 400, 558, 300, 18, Justification::centred);
        }

        // Footer / status.
        g.setColour (Colour (0xff6f7f96));
        g.setFont (Font (FontOptions (9.0f).withName ("Segoe UI").withStyle ("Bold")));
        g.drawText ("SELECT  →  SHAPE  →  APPLY  →  PREVIEW", 26, 770, 420, 14, Justification::centredLeft);
        g.setColour (look.accent.withAlpha (0.8f));
        g.fillEllipse (1045, 773, 6, 6);
    }

    void resized() override
    {
        const float sx = (float) getWidth() / 1100.0f;
        const float sy = (float) getHeight() / 800.0f;
        auto place = [sx, sy] (Component& c, int x, int y, int w, int h)
        {
            c.setBounds (roundToInt (x * sx), roundToInt (y * sy),
                         roundToInt (w * sx), roundToInt (h * sy));
        };

        place (record, 770, 36, 126, 42);
        place (open, 910, 36, 144, 42);

        for (int i = 0; i < FX_COUNT; ++i)
            place (effects[i], 24 + i * 150, 420, 142, 46);

        for (int i = 0; i < PARAM_COUNT; ++i)
        {
            const int x = 78 + i * 205;
            place (labels[i], x, 518, 126, 20);
            place (knobs[i], x, 535, 126, 132);
        }

        place (preview, 24, 710, 104, 40);
        place (apply, 138, 710, 124, 40);
        place (undo, 276, 710, 82, 40);
        place (redo, 370, 710, 82, 40);
        place (bypass, 464, 710, 112, 40);
        place (remove, 588, 710, 94, 40);
        place (clearAll, 694, 710, 108, 40);
        place (exportWav, 814, 710, 116, 40);
        place (dragToDaw, 942, 710, 134, 40);
        place (status, 26, 750, 900, 20);

        waveform = Rectangle<int> (roundToInt (24 * sx), roundToInt (112 * sy),
                                   roundToInt (1052 * sx), roundToInt (270 * sy));
    }
};

AudioProcessorEditor* KesitProcessor::createEditor() { return new KesitEditor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new KesitProcessor(); }
