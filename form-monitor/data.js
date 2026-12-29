// India-only sample enquiries. Every one is marked as a test, and the default
// address uses example.com (reserved), so no real person can be contacted.
const FIRST = ['Aarav', 'Ananya', 'Rohan', 'Priya', 'Kabir', 'Meera', 'Arjun', 'Kavya', 'Farhan', 'Simran', 'Joseph', 'Lakshmi', 'Debjit', 'Nandini', 'Harpreet', 'Zoya'];
const LAST = ['Sharma', 'Iyer', 'Patel', 'Reddy', 'Khan', 'Banerjee', 'Singh', 'Nair', 'Deshmukh', 'Gupta', 'Fernandes', 'Kulkarni', 'Bora', 'Mishra'];
const CITY = ['Mumbai', 'New Delhi', 'Bengaluru', 'Hyderabad', 'Chennai', 'Kolkata', 'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Kochi', 'Indore', 'Guwahati', 'Chandigarh'];
const BUSINESS = ['a handloom saree store', 'a cloud kitchen', 'an Ayurvedic skincare brand', 'a coaching institute', 'a boutique hotel', 'a D2C spice brand', 'an interior design studio', 'a dental clinic'];
const NEED = ['a new website', 'a brand identity refresh', 'social media management', 'a product launch video', 'a Diwali campaign', 'packaging design'];
const BUDGET = ['₹50,000', '₹75,000', '₹1.5 lakh', '₹3 lakh', '₹5 lakh'];

const pick = (list, rng) => list[Math.floor(rng() * list.length)];

function makeEntry({ id, email, phone, rng = Math.random }) {
  const first = pick(FIRST, rng);
  const last = pick(LAST, rng);
  return {
    firstName: first,
    lastName: `${last} (TEST)`,
    email: email || `${first}.${last}@example.com`.toLowerCase(),
    phone: phone || '', // optional on the form; a made-up number could be someone's
    message: `[TEST - AUTOMATED MONITOR - ${id}] We run ${pick(BUSINESS, rng)} in ${pick(CITY, rng)} and need ${pick(NEED, rng)}. Budget is around ${pick(BUDGET, rng)}. Please ignore: this is not a real enquiry.`,
  };
}

module.exports = { makeEntry };
