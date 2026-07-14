import pandas as pd

# Load datasets
donor_df = pd.read_csv('datasets/synthetic_donors.csv')
recipient_df = pd.read_csv('datasets/synthetic_recipients.csv')

# Function to match donors for a recipient
def match_donors(recipient):
    # Filter donors by blood type and city
    matched = donor_df[
        (donor_df['Blood_Type'] == recipient['Blood_Type_Required']) &
        (donor_df['City'] == recipient['City'])
    ]
    return matched

# Loop through all recipients and print matching donors
for idx, recipient in recipient_df.iterrows():
    print(f"\nRecipient: {recipient['Name']} | Blood Needed: {recipient['Blood_Type_Required']} | City: {recipient['City']}")
    matches = match_donors(recipient)
    if not matches.empty:
        print("Matching Donors:")
        print(matches[['Donor_ID', 'Name', 'Blood_Type', 'City', 'Contact']])
    else:
        print("No matching donors found.")
