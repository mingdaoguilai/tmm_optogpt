"""Choose a gradual evolution endpoint using independently audited spectra."""

ACCEPTABLE_REGRESSION_PP = .05
MEANINGFUL_GAIN_PP = .10


def compare_audits(reference, proposal):
    """Compare audits for the same requirements and grid in percentage points."""
    fields = ('channel', 'start_nm', 'end_nm', 'kind')
    reference_bands = reference['bands']
    proposed_bands = proposal['bands']
    if ([tuple(band[field] for field in fields) for band in reference_bands]
            != [tuple(band[field] for field in fields) for band in proposed_bands]):
        raise ValueError('Cannot compare audits with different scored bands')

    mean_change = proposal['mean_violation_pp'] - reference['mean_violation_pp']
    peak_change = proposal['max_violation_pp'] - reference['max_violation_pp']
    band_changes = [100 * (new['max_violation'] - old['max_violation'])
                    for old, new in zip(reference_bands, proposed_bands)]
    protects = max([mean_change, peak_change, *band_changes]) <= ACCEPTABLE_REGRESSION_PP
    gains = protects and min(mean_change, peak_change) <= -MEANINGFUL_GAIN_PP
    return {'mean_change_pp': mean_change, 'peak_change_pp': peak_change,
            'band_peak_changes_pp': band_changes,
            'pass_rate_change': proposal['pass_rate'] - reference['pass_rate'],
            'protects_quality': protects, 'gains_quality': gains}


def select_audited_branch(reference, audits):
    comparisons = {index: compare_audits(reference, audit) for index, audit in audits.items()}
    eligible = [index for index, comparison in comparisons.items() if comparison['gains_quality']]
    winner = min(eligible, key=lambda index: (audits[index]['mean_violation_pp'],
        audits[index]['max_violation_pp'], audits[index]['layers'], index), default=None)
    return winner, comparisons
