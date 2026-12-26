#include <juce_audio_utils/juce_audio_utils.h>
using namespace juce;
static String T (const char* s) { return String::fromUTF8 (s); }
static const char* names[] = { "Reverse", "Throw", "Stutter", "Tape", "Demon", "Doubler", "Phone" };
static const Colour fxColours[] = {
    Colour (0xffa855f7),
    Colour (0xff06b6d4),
    Colour (0xfff59e0b),
    Colour (0xff10b981),
    Colour (0xffef4444),
    Colour (0xffec4899),
    Colour (0xff60a5fa)
};

static const float presets[7][5] = {
    { 1.00f,   0, 0.00f, 0.00f, 120 },
    { 0.72f,   0, 0.12f, 0.15f, 120 },
    { 0.80f,   0, 0.08f, 0.10f, 120 },
    { 0.75f,   0, 0.18f, 0.08f, 120 },
    { 0.85f, -12, 0.45f, 0.20f, 120 },
    { 0.70f,   0, 0.12f, 0.15f, 120 },
    { 0.90f,   0, 0.15f, 0.00f, 120 }
};
struct Region { int a, b, fx; float amount, pitch, drive, bright, bpm; };

static float readAt (const float* d, int n, double p)
{
    if (p < 0 || p >= n - 1) return 0.0f;
    int i = (int) p; float f = (float) (p - i);
    return d[i] + f * (d[i + 1] - d[i]);
}

// iki taneli basit perde kaydirma
static float shifted (const float* d, int n, int i, double ratio, double win)
{
    double ph = std::fmod (i * std::abs (1.0 - ratio), win);
    float out = 0;
    for (int k = 0; k < 2; ++k)
    {
        double q = std::fmod (ph + k * win * 0.5, win);
        double delay = ratio < 1.0 ? q : win - q;
        out += readAt (d, n, i - delay) * (float) std::sin (MathConstants<double>::pi * q / win);
    }
    return out * 0.8f;
}

static void apply (AudioBuffer<float>& out, const Region& r, double sr)
{
    const int len = r.b - r.a;
    if (len < 64 || r.b > out.getNumSamples()) return;
    for (int c = 0; c < out.getNumChannels(); ++c)
    {
        auto* o = out.getWritePointer (c);
        std::vector<float> in (o + r.a, o + r.b), w (in);
        const float* d = in.data();
        const float m = r.amount;
        const int slice = jmax (64, (int) (sr * 60.0 / r.bpm / (m > 0.66f ? 8 : m > 0.33f ? 4 : 2)));
        double tape = 0; float low = 0, hp = 0, lp = 0;
        const float aHp = (float) std::exp (-MathConstants<double>::twoPi * 400 / sr);
        const float aLp = (float) std::exp (-MathConstants<double>::twoPi * 3000 / sr);
        for (int i = 0; i < len; ++i)
        {
            float x = d[i], y = x;
            switch (r.fx)
            {
                case 0: y = x + m * (d[len - 1 - i] - x); break;
                case 2: y = d[i % jmin (slice, len)]; break;
                case 3: y = readAt (d, len, tape); tape += jmax (0.0, 1.0 - m * (double) i / len); break;
                case 4: y = x + m * (shifted (d, len, i, std::pow (2.0, r.pitch / 12.0), sr * 0.05) - x); break;
                case 5: y = 0.8f * x + m * shifted (d, len, jmax (0, i - (int) (sr * (c == 0 ? 0.018 : 0.028))), c == 0 ? 1.006 : 0.994, sr * 0.05); break;
                case 6: hp = aHp * hp + (1 - aHp) * x; lp = aLp * lp + (1 - aLp) * (x - hp); y = x + m * (lp * 1.6f - x); break;
                default: break;
            }
            const float g = 1.0f + 8.0f * r.drive;
            y = y * (1 - r.drive) + r.drive * std::tanh (y * g) / std::tanh (g);
            low += 0.25f * (y - low);
            y += (y - low) * r.bright * 1.5f;
            const float fade = jmin (1.0f, jmin (i, len - 1 - i) / (float) (sr * 0.005));
            w[(size_t) i] = x + fade * (y - x);
        }
        std::copy (w.begin(), w.end(), o + r.a);
        if (r.fx == 1) // Throw: bolgeden sonra yanki
        {
            const int step = (int) (sr * 60.0 / r.bpm / 2);
            float gain = 0.3f + 0.6f * m;
            for (int e = 1; e <= 5; ++e, gain *= 0.6f)
                for (int i = 0; i < len && r.a + e * step + i < out.getNumSamples(); ++i)
                    o[r.a + e * step + i] += gain * in[(size_t) i];
        }
    }
}

struct Proc : AudioProcessor
{
    Proc() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo())
                                              .withOutput ("Out", AudioChannelSet::stereo())) {}
    AudioBuffer<float> source, result, capture;
    std::vector<Region> regions;
    SpinLock lock;
    double sr = 44100, sourceRate = 44100;
    std::atomic<bool> recording { false }, playing { false };
    std::atomic<int> captured { 0 };
    double playPos = 0;

    void prepareToPlay (double rate, int) override
    {
        recording = false;
        sr = rate;
        capture.setSize (2, (int) (rate * 60));
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainInputChannelSet() == AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }
    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override
    {
        const int n = buf.getNumSamples();
        if (recording)
        {
            const int at = captured, k = jmin (n, capture.getNumSamples() - at);
            for (int c = 0; c < 2; ++c) capture.copyFrom (c, at, buf, c, 0, k);
            captured = at + k;
        }
        if (! playing) return;
        const SpinLock::ScopedTryLockType l (lock);
        if (! l.isLocked()) return;
        buf.clear();
        for (int i = 0; i < n; ++i, playPos += sourceRate / sr)
        {
            if (playPos >= result.getNumSamples() - 1) { playing = false; break; }
            for (int c = 0; c < 2; ++c)
                buf.setSample (c, i, readAt (result.getReadPointer (c), result.getNumSamples(), playPos));
        }
    }
    void render()
    {
        AudioBuffer<float> tmp;
        tmp.makeCopyOf (source);
        for (auto& r : regions) apply (tmp, r, sourceRate);
        const SpinLock::ScopedLockType l (lock);
        std::swap (result, tmp);
    }
    void setSource (AudioBuffer<float>&& b, double rate)
    {
        playing = false; source = std::move (b); sourceRate = rate; regions.clear(); render();
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "Kesit"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}
};


struct Editor : AudioProcessorEditor, DragAndDropContainer
{
    Proc& p;

    TextButton rec, open { T ("WAV aç") }, play { "Dinle / Dur" },
        undo { "Geri al" }, save { "WAV kaydet" },
        drag { T ("DAW'a sürükle") }, applyFx { T ("Efekti Uygula") };

    TextButton fx[7];
    Slider s[5];
    Label lab[5];

    float settings[7][5] {};
    std::unique_ptr<FileChooser> chooser;

    Rectangle<int> wave { 20, 60, 720, 180 };
    int selA = 0, selB = 0, current = 0;

    const char* paramNames[5] {
        "Miktar", "Perde", "Doygunluk", "Parlaklık", "BPM"
    };

    Editor (Proc& pr) : AudioProcessorEditor (pr), p (pr)
    {
        setSize (760, 520);

        for (int i = 0; i < 7; ++i)
        {
            for (int j = 0; j < 5; ++j)
                settings[i][j] = presets[i][j];

            fx[i].setButtonText (names[i]);
            fx[i].setClickingTogglesState (true);
            fx[i].setColour (TextButton::buttonColourId, Colour (0xff171923));
            fx[i].setColour (TextButton::buttonOnColourId,
                             fxColours[i].withAlpha (0.35f));
            fx[i].setColour (TextButton::textColourOffId, Colours::white);
            fx[i].setColour (TextButton::textColourOnId, Colours::white);

            addAndMakeVisible (fx[i]);

            fx[i].onClick = [this, i]
            {
                saveCurrentSettings();

                current = i;

                for (int k = 0; k < 7; ++k)
                    fx[k].setToggleState (k == i, dontSendNotification);

                loadCurrentSettings();
                updateColours();
                repaint();
            };
        }

        for (int i = 0; i < 5; ++i)
        {
            s[i].setRange (
                i == 1 ? -24 : i == 4 ? 60 : 0,
                i == 1 ? 12 : i == 4 ? 200 : 1,
                i == 1 || i == 4 ? 1 : 0.01
            );

            s[i].setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            s[i].setTextBoxStyle (Slider::TextBoxBelow, false, 76, 22);
            s[i].setValue (settings[0][i]);

            s[i].setColour (Slider::textBoxTextColourId, Colours::white);
            s[i].setColour (Slider::textBoxBackgroundColourId, Colour (0xff171923));
            s[i].setColour (Slider::textBoxOutlineColourId, Colour (0xff303040));
            s[i].setColour (Slider::rotarySliderOutlineColourId, Colour (0xff303040));

            lab[i].setText (T (paramNames[i]), dontSendNotification);
            lab[i].setJustificationType (Justification::centred);
            lab[i].setColour (Label::textColourId, Colours::white);

            addAndMakeVisible (s[i]);
            addAndMakeVisible (lab[i]);
        }

        for (auto* b : { &rec, &open, &play, &undo, &save, &drag, &applyFx })
            addAndMakeVisible (b);

        rec.setButtonText (p.recording ? "Durdur" : "Yakala");

        applyFx.setColour (TextButton::buttonColourId, Colour (0xff252039));
        applyFx.setColour (TextButton::buttonOnColourId, fxColours[0]);
        applyFx.setColour (TextButton::textColourOffId, Colours::white);
        applyFx.setColour (TextButton::textColourOnId, Colours::white);

        applyFx.onClick = [this]
        {
            saveCurrentSettings();

            if (selB - selA < 64 || p.source.getNumSamples() == 0)
                return;

            p.regions.push_back ({
                selA, selB, current,
                settings[current][0],
                settings[current][1],
                settings[current][2],
                settings[current][3],
                settings[current][4]
            });

            p.render();
            repaint();
        };

        updateColours();

        rec.onClick = [this]
        {
            if (! p.recording)
            {
                p.playing = false;
                p.captured = 0;
                p.recording = true;
                rec.setButtonText ("Durdur");
                return;
            }

            p.recording = false;
            rec.setButtonText ("Yakala");

            if (p.captured < 64)
                return;

            AudioBuffer<float> b (2, p.captured.load());

            for (int c = 0; c < 2; ++c)
                b.copyFrom (c, 0, p.capture, c, 0, b.getNumSamples());

            p.setSource (std::move (b), p.sr);
            selA = selB = 0;
            repaint();
        };

        open.onClick = [this]
        {
            chooser = std::make_unique<FileChooser> (
                T ("Ses dosyası seç"), File(), "*.wav");

            chooser->launchAsync (
                FileBrowserComponent::openMode |
                FileBrowserComponent::canSelectFiles,
                [this] (const FileChooser& c)
                {
                    AudioFormatManager m;
                    m.registerBasicFormats();

                    std::unique_ptr<AudioFormatReader> r (
                        m.createReaderFor (c.getResult()));

                    if (r == nullptr || r->lengthInSamples > r->sampleRate * 600)
                        return;

                    AudioBuffer<float> b (2, (int) r->lengthInSamples);
                    r->read (&b, 0, b.getNumSamples(), 0, true, true);

                    p.setSource (std::move (b), r->sampleRate);
                    selA = selB = 0;
                    repaint();
                });
        };

        play.onClick = [this]
        {
            if (p.playing)
            {
                p.playing = false;
                return;
            }

            {
                const SpinLock::ScopedLockType l (p.lock);
                p.playPos = 0;
            }

            p.playing = true;
        };

        undo.onClick = [this]
        {
            if (! p.regions.empty())
            {
                p.regions.pop_back();
                p.render();
                repaint();
            }
        };

        save.onClick = [this]
        {
            chooser = std::make_unique<FileChooser> (
                "Kaydet", File(), "*.wav");

            chooser->launchAsync (
                FileBrowserComponent::saveMode |
                FileBrowserComponent::warnAboutOverwriting,
                [this] (const FileChooser& c)
                {
                    if (c.getResult() != File())
                        write (c.getResult().withFileExtension ("wav"));
                });
        };

        drag.addMouseListener (this, false);
    }

    ~Editor() override
    {
        drag.removeMouseListener (this);
    }

    void saveCurrentSettings()
    {
        for (int i = 0; i < 5; ++i)
            settings[current][i] = (float) s[i].getValue();
    }

    void loadCurrentSettings()
    {
        for (int i = 0; i < 5; ++i)
            s[i].setValue (settings[current][i], dontSendNotification);
    }

    void updateColours()
    {
        const Colour accent = fxColours[current];

        for (int i = 0; i < 5; ++i)
        {
            s[i].setColour (Slider::thumbColourId, accent);
            s[i].setColour (Slider::rotarySliderFillColourId, accent);
            s[i].setColour (Slider::rotarySliderOutlineColourId,
                            accent.withAlpha (0.25f));
        }

        applyFx.setColour (
            TextButton::buttonColourId, accent.withAlpha (0.25f));
    }

    bool write (const File& f)
    {
        if (p.result.getNumSamples() == 0)
            return false;

        f.deleteFile();

        std::unique_ptr<FileOutputStream> os (f.createOutputStream());

        if (os == nullptr)
            return false;

        WavAudioFormat wav;

        std::unique_ptr<AudioFormatWriter> w (
            wav.createWriterFor (os.get(), p.sourceRate, 2, 24, {}, 0));

        if (w == nullptr)
            return false;

        os.release();

        return w->writeFromAudioSampleBuffer (
            p.result, 0, p.result.getNumSamples());
    }

    int sampleAt (int x) const
    {
        return (int) (
            (double) jlimit (0, wave.getWidth(), x - wave.getX())
            / wave.getWidth() * p.source.getNumSamples());
    }

    void mouseDown (const MouseEvent& e) override
    {
        if (e.eventComponent == this && wave.contains (e.getPosition()))
        {
            selA = selB = sampleAt (e.x);
            repaint();
        }
    }

    void mouseDrag (const MouseEvent& e) override
    {
        if (e.eventComponent == &drag)
        {
            if (isDragAndDropActive() ||
                e.getDistanceFromDragStart() < 6)
                return;

            auto f = File::getSpecialLocation (
                File::userMusicDirectory).getChildFile ("Kesit");

            f.createDirectory();
            f = f.getNonexistentChildFile ("kesit", ".wav");

            if (write (f))
                DragAndDropContainer::performExternalDragDropOfFiles (
                    { f.getFullPathName() }, false, this);
        }
        else if (wave.contains (e.getMouseDownPosition()))
        {
            const int x = sampleAt (e.x);
            const int start = sampleAt (e.getMouseDownX());

            selA = jmin (x, start);
            selB = jmax (x, start);

            repaint();
        }
    }

    void paint (Graphics& g) override
    {
        g.fillAll (Colour (0xff090a10));

        g.setColour (Colour (0xff171923));
        g.fillRoundedRectangle (10.0f, 8.0f, 740.0f, 42.0f, 10.0f);

        g.setColour (fxColours[current]);
        g.setFont (Font (26.0f, Font::bold));
        g.drawText (T ("KESİT"), 22, 12, 150, 34,
                    Justification::centredLeft);

        g.setColour (Colours::grey);
        g.setFont (13.0f);
        g.drawText (T ("VOCAL EFFECT STUDIO"), 170, 18, 200, 24,
                    Justification::centredLeft);

        g.setColour (Colour (0xff11131d));
        g.fillRoundedRectangle (wave.toFloat(), 10.0f);

        g.setColour (fxColours[current].withAlpha (0.15f));
        g.drawRoundedRectangle (wave.toFloat(), 10.0f, 1.5f);

        const int n = p.result.getNumSamples();

        if (n == 0)
        {
            g.setColour (Colours::grey);
            g.drawText (T ("Yakala'ya bas veya WAV aç"),
                        wave, Justification::centred);
            return;
        }

        g.setColour (fxColours[current]);

        for (int x = 0; x < wave.getWidth(); ++x)
        {
            const int a = (int) ((int64) x * n / wave.getWidth());
            const int b = (int) ((int64) (x + 1) * n / wave.getWidth());

            const float h = p.result.getMagnitude (
                0, a, jmax (1, b - a)) * wave.getHeight() * 0.5f;

            g.drawVerticalLine (
                wave.getX() + x,
                wave.getCentreY() - h,
                wave.getCentreY() + h + 1);
        }

        if (selB > selA)
        {
            g.setColour (fxColours[current].withAlpha (0.22f));

            g.fillRect (
                wave.getX() + (float) selA / n * wave.getWidth(),
                (float) wave.getY(),
                (float) (selB - selA) / n * wave.getWidth(),
                (float) wave.getHeight());
        }
    }

    void resized() override
    {
        rec.setBounds (500, 14, 110, 32);
        open.setBounds (630, 14, 110, 32);

        for (int i = 0; i < 7; ++i)
            fx[i].setBounds (20 + i * 104, 252, 96, 42);

        for (int i = 0; i < 5; ++i)
        {
            lab[i].setBounds (20 + i * 146, 302, 136, 22);
            s[i].setBounds (20 + i * 146, 325, 136, 125);
        }

        applyFx.setBounds (300, 458, 160, 38);
        play.setBounds (20, 458, 120, 38);
        undo.setBounds (150, 458, 100, 38);
        save.setBounds (480, 458, 120, 38);
        drag.setBounds (610, 458, 130, 38);
    }
};

AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
