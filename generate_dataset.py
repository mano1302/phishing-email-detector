"""
generate_dataset.py
--------------------
Generates a synthetic but realistic labeled dataset of phishing and
legitimate emails for training the phishing detection model.

Run:
    python data/generate_dataset.py

Output:
    data/emails.csv  (columns: text, label)   label: 1 = Phishing, 0 = Safe
"""

import csv
import random

random.seed(42)

# ---------------------------------------------------------------------
# Building blocks for PHISHING emails
# ---------------------------------------------------------------------
phishing_subjects = [
    "Urgent: Your Account Has Been Suspended",
    "Action Required: Verify Your Identity Now",
    "Your Payment Could Not Be Processed",
    "Security Alert: Unusual Sign-in Activity",
    "Final Notice: Your Account Will Be Closed",
    "Congratulations! You Have Won a Prize",
    "Your Package Could Not Be Delivered",
    "Immediate Action Needed: Password Expired",
    "Your Bank Account Has Been Locked",
    "Refund Pending: Confirm Your Bank Details",
]

phishing_bodies = [
    "Dear Customer, we detected unusual activity on your account. "
    "Click the link below immediately to verify your identity or your "
    "account will be suspended within 24 hours. http://secure-{brand}-verify.com/login",

    "Your {brand} account has been limited due to suspicious activity. "
    "Please confirm your details urgently by clicking here: http://{brand}-update-account.net/confirm "
    "Failure to act within 12 hours will result in permanent suspension.",

    "Congratulations! You have been selected to win a $1000 gift card. "
    "Claim your prize now before it expires: http://claim-your-prize-{brand}.com/win "
    "Limited time offer, act now!",

    "We could not process your last payment. Update your billing information "
    "immediately to avoid service interruption: http://billing-{brand}-support.com/pay "
    "This is your final notice.",

    "Your password will expire in 24 hours. Click here to reset it now and "
    "avoid losing access to your account: http://{brand}-password-reset.org/reset",

    "Dear user, your parcel could not be delivered due to incomplete address. "
    "Please confirm your shipping details and pay a small redelivery fee here: "
    "http://track-{brand}-delivery.com/confirm",

    "ALERT: We noticed a login attempt from an unrecognized device. "
    "If this wasn't you, verify your account immediately or it will be locked: "
    "http://account-{brand}-secure-login.com/verify",

    "Your bank account has been temporarily locked for security reasons. "
    "Verify your identity now by entering your card number and PIN here: "
    "http://{brand}-bank-verify.com/secure",
]

brands = ["paypal", "amazon", "netflix", "apple", "microsoft", "chase",
          "bankofamerica", "dhl", "fedex", "irs", "facebook", "instagram"]

phishing_urgency_words = ["urgent", "immediately", "verify now", "act now",
                           "limited time", "final notice", "click here",
                           "suspended", "locked", "confirm your account",
                           "winner", "claim now", "expire"]

# ---------------------------------------------------------------------
# Building blocks for LEGITIMATE emails
# ---------------------------------------------------------------------
legit_subjects = [
    "Meeting Reminder: Project Sync Tomorrow",
    "Your Monthly Newsletter",
    "Invoice for Your Recent Purchase",
    "Weekly Team Standup Notes",
    "Your Order Has Shipped",
    "Welcome to Our Service",
    "Reminder: Submit Your Timesheet",
    "Quarterly Performance Report",
    "Your Subscription Receipt",
    "Notes from Today's Call",
]

legit_bodies = [
    "Hi team, just a reminder that our project sync meeting is scheduled "
    "for tomorrow at 10 AM in the main conference room. Please bring your "
    "status updates. Thanks, Project Manager.",

    "Hello, thank you for your recent purchase. Your invoice #{num} is "
    "attached for your records. Your order will arrive within 5-7 business "
    "days. Contact support@company.com if you have questions.",

    "Hi everyone, here are the notes from this week's standup. We discussed "
    "progress on the new feature release and agreed to revisit timelines "
    "next Monday. Let me know if I missed anything.",

    "Dear customer, your order #{num} has shipped and is on its way. You "
    "can track your shipment using the tracking number provided in your "
    "account dashboard. Thank you for shopping with us.",

    "Welcome aboard! We're excited to have you as part of our community. "
    "Feel free to explore your dashboard and reach out to our support team "
    "if you need any help getting started.",

    "Hi, this is a friendly reminder to submit your timesheet for this week "
    "by Friday end of day. Let me know if you run into any issues with the "
    "portal.",

    "Hello, please find attached the quarterly performance report for "
    "review. We will discuss the highlights during next week's all-hands "
    "meeting. Let me know if you have any questions beforehand.",

    "Thank you for subscribing. Your payment receipt for this month is "
    "attached. You can manage your subscription anytime from your account "
    "settings page.",
]

legit_signoffs = [
    "Best regards,\nThe Team",
    "Thanks,\nCustomer Support",
    "Sincerely,\nHR Department",
    "Cheers,\nProject Manager",
    "Best,\nBilling Department",
]


def make_phishing_email():
    subject = random.choice(phishing_subjects)
    body_template = random.choice(phishing_bodies)
    brand = random.choice(brands)
    body = body_template.format(brand=brand)
    extra = " " + random.choice(phishing_urgency_words).capitalize() + "!"
    full_text = f"Subject: {subject}\n{body}{extra}"
    return full_text


def make_legit_email():
    subject = random.choice(legit_subjects)
    body_template = random.choice(legit_bodies)
    body = body_template.format(num=random.randint(10000, 99999))
    signoff = random.choice(legit_signoffs)
    full_text = f"Subject: {subject}\n{body}\n{signoff}"
    return full_text


def generate_dataset(n_per_class=250, out_path="data/emails.csv"):
    rows = []
    for _ in range(n_per_class):
        rows.append((make_phishing_email(), 1))
    for _ in range(n_per_class):
        rows.append((make_legit_email(), 0))

    random.shuffle(rows)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)

    print(f"Generated {len(rows)} emails -> {out_path}")


if __name__ == "__main__":
    generate_dataset()
