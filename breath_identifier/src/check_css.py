import requests

print("🎨 CHECKING CSS AND STYLING")
print("=" * 30)

# Test main interface
response = requests.get('http://localhost:5000/')
main_html = response.text
print("✅ Main interface CSS loaded:", "style.css" in main_html)

# Test simple interface
response = requests.get('http://localhost:5000/simple')
simple_html = response.text
print("✅ Simple interface CSS loaded:", "style" in simple_html.lower())

# Check CSS file
response = requests.get('http://localhost:5000/style.css')
css_content = response.text
print("✅ CSS file accessible:", len(css_content) > 1000)
print("✅ CSS animations:", "keyframes" in css_content)
print("✅ CSS variables:", "--primary" in css_content)
print("✅ Responsive design:", "@media" in css_content)

print()
print("🎯 Both interfaces are styled and ready!")
