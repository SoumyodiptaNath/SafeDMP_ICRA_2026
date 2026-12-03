from setuptools import find_packages, setup

package_name = 'dmp_stt_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='soumyodipta',
    maintainer_email='soumyodipta@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            f"controller_bringup = {package_name}.Motion_Planner:main",
            f"franka_bringup = {package_name}.Franka_Sim:main"
        ],
    },
)
