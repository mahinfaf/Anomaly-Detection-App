import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

REQUIRED_COLUMNS = [
    'transaction_id',
    'amount',
    'customer_typical_amount',
    'transactions_last_hour',
    'minutes_since_previous',
    'account_age_days',
]

# ---- load the trained model (unchanged) ----
@st.cache_resource
def load_bundle():
    return joblib.load('model.joblib')

bundle = load_bundle()
model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']


def validate_transaction(amount, typical, last_hour, gap, age):
    """Return a list of validation error messages for a single transaction."""
    errors = []
    values = [amount, typical, last_hour, gap, age]
    if any(pd.isna(v) or np.isinf(v) for v in values):
        errors.append('One or more numeric fields are missing (NaN) or infinite.')
        return errors
    if amount <= 0:
        errors.append('Transaction amount must be greater than $0.')
    if typical <= 0:
        errors.append("Customer's typical amount must be greater than $0 (prevents division by zero).")
    if last_hour < 0 or gap < 0 or age < 0:
        errors.append('Counts, minutes since previous transaction, and account age cannot be negative.')
    return errors


def score(amount, typical, last_hour, gap, age):
    """Turn one valid transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    return float(-model.score_samples(row)[0])


# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=0.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=0.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        errors = validate_transaction(amount, typical, last_hour, gap, age)
        if errors:
            st.error('**Cannot score transaction due to invalid input:**\n- ' + '\n- '.join(errors))
            st.info('**Next step:** Correct the highlighted values above so all amounts are positive and counts/times are non-negative, then click **Score this transaction** again.')
        else:
            s = score(amount, typical, last_hour, gap, age)
            if s > cutoff:
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
            else:
                st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')
            share = (history_scores < s).mean() * 100
            st.write(f'This is more unusual than {share:.0f}% of past transactions.')

# ---- tab 2: transactions arriving one by one ----
with tab2:
    st.write('Press the button to process incoming transactions one at a time.')
    uploaded_file = st.file_uploader(
        'Optional: Upload a custom transaction CSV (defaults to new_transactions.csv)',
        type=['csv']
    )
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        # Protection 2: File & Schema Verification
        if uploaded_file is not None:
            source = uploaded_file
        elif os.path.exists('new_transactions.csv'):
            source = 'new_transactions.csv'
        else:
            st.error('**Stream Unavailable:** `new_transactions.csv` was not found in the repository.')
            st.info('**Next step:** Upload a valid transaction CSV file using the uploader above or restore `new_transactions.csv` in the app directory.')
            st.stop()

        try:
            stream = pd.read_csv(source)
        except Exception as e:
            st.error(f'**Stream Read Error:** Could not parse the CSV file ({e}).')
            st.info('**Next step:** Verify the file is a valid, comma-separated UTF-8 CSV and try again.')
            st.stop()

        if stream.empty:
            st.warning('**Empty Stream:** The transaction file contains 0 rows.')
            st.info('**Next step:** Provide a CSV file containing at least one transaction row.')
            st.stop()

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in stream.columns]
        if missing_cols:
            st.error(f'**Schema Mismatch:** Missing required columns: `{", ".join(missing_cols)}`.')
            st.info(f'**Next step:** Ensure the CSV includes all required headers: `{", ".join(REQUIRED_COLUMNS)}`.')
            st.stop()

        box = st.empty()
        counts = st.empty()
        st.subheader('Sent to review')
        table = st.empty()
        flagged = []
        invalid_count = 0

        for i, r in stream.iterrows():
            tx_id = r.get('transaction_id', f'ROW-{i}')
            errors = validate_transaction(
                r['amount'],
                r['customer_typical_amount'],
                r['transactions_last_hour'],
                r['minutes_since_previous'],
                r['account_age_days'],
            )

            if errors:
                # Protection 1 in stream: Quarantine invalid records to review instead of crashing or passing
                invalid_count += 1
                reason = '; '.join(errors)
                flagged.append({
                    'id': tx_id,
                    'amount': r['amount'],
                    'typical': r['customer_typical_amount'],
                    'last_hour': r['transactions_last_hour'],
                    'score': None,
                    'status': f'INVALID DATA ({reason})'
                })
                box.warning(f'{tx_id}: Invalid input data -> Sent to MANUAL REVIEW ({reason})')
            else:
                s = score(
                    r['amount'],
                    r['customer_typical_amount'],
                    r['transactions_last_hour'],
                    r['minutes_since_previous'],
                    r['account_age_days'],
                )
                msg = f"{tx_id}: ${r['amount']:.2f}  score {s:.3f}"
                if s > cutoff:
                    flagged.append({
                        'id': tx_id,
                        'amount': r['amount'],
                        'typical': r['customer_typical_amount'],
                        'last_hour': r['transactions_last_hour'],
                        'score': round(s, 3),
                        'status': 'ANOMALY'
                    })
                    box.error(msg + '  ->  REVIEW')
                else:
                    box.info(msg + '  ->  ok')

            counts.write(
                f'Received **{i + 1}** of {len(stream)}.  '
                f'Sent to review: **{len(flagged)}** (Invalid rows quarantined: **{invalid_count}**)'
            )
            if flagged:
                table.dataframe(pd.DataFrame(flagged), hide_index=True)
            time.sleep(pause)

        st.success(f'Done. {len(flagged)} transactions were sent to review.')
        if invalid_count > 0:
            st.warning(
                f'**Data Quality Alert:** {invalid_count} transaction(s) contained missing or invalid values '
                'and were automatically routed to manual review. Check the upstream payment feed.'
            )

        if 'needs_review' in stream.columns:
            answer = stream.set_index('transaction_id')['needs_review']
            hits = sum(answer[f['id']] for f in flagged if f['id'] in answer)
            st.write(f'{hits} of the {len(flagged)} flagged transactions really needed '
                     f'review. In total, {answer.sum()} transactions needed review.')
