"""
Category Mapping Utilities
"""

CATEGORY_MAPPING = {
    "Shipping & Delivery Issues": "Logistics",
    "Free Shipping Promotion Issues": "Promotion & Marketing",
    "Refund & Balance Issues": "Payment & Transaction Issues",
    "Payment Method Issues": "Payment & Transaction Issues",
    "Advertising & Promotional Ads": "Promotion & Marketing",
    "Voucher & Benefits Issues": "Promotion & Marketing",
    "Discount & Pricing Promotion Issues": "Promotion & Marketing",
    "App Performance Issues": "Application Issues",
    "Application Bugs": "Application Issues",
    "Application Responsiveness Issues": "Application Issues",
    "Application Update Issues": "Application Issues",
    "Account Login Issues": "Account & Verification",
    "Account Verification Issues": "Account & Verification",
    "Customer Service Issues": "Customer Service",
    "Cash on Delivery (COD) Issues": "Payment & Transaction Issues",
    "Product Pricing Issues": "Pricing",
    "Healthcare Service Issues": "Healthcare Services",
    "Shopping Experience Issues": "Shopping Experience",
    "General User Dissatisfaction": "General Feedback"
}


def map_category(topic_label):
    """
    Map topic labels to broader business categories.
    """
    if not isinstance(topic_label, str):
        return "General Feedback"
    return CATEGORY_MAPPING.get(topic_label, "General Feedback")
