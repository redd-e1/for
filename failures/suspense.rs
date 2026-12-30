use std::{thread, time::Duration};

fn main() {
    for i in (1..=10).rev() {
        println!("T-{i}");
        thread::sleep(Duration::from_secs(1));
    }
    println!("LIFTOFF");
}
