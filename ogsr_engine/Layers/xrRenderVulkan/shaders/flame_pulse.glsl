#ifdef __cplusplus
inline float flamePulse(float phase)
{
    using std::sin;
#else
float flamePulse(float phase)
{
#endif
    return 0.94f + 0.06f * sin(phase * 17.0f) + 0.04f * sin(phase * 29.0f);
}
